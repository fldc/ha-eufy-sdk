"""Remux a growing H.264 recording into an in-memory HLS event, without encoding."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import secrets
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_LOGGER = logging.getLogger(__name__)
INDEX = "index.m3u8"
INIT = "init.mp4"
SEGMENT = re.compile(r"s[0-9]+\.m4s")
MAX_BYTES = 64 * 1024 * 1024
MAX_FILES = 512


class _Reader:
    """Let libav pull chunks from the shared download, off the HA event loop."""

    def __init__(self, read: Callable[[int, int], Awaitable[bytes]]) -> None:
        self._loop = asyncio.get_running_loop()
        self._read = read
        self._offset = 0

    def read(self, size: int) -> bytes:
        """Block only the remux worker, never the download or another player."""
        future = asyncio.run_coroutine_threadsafe(
            self._read(self._offset, size), self._loop
        )
        try:
            data = future.result(timeout=95)
        except TimeoutError:
            future.cancel()
            raise
        self._offset += len(data)
        return data


def _remux(reader: _Reader, publish: Callable[[str, bytes], None]) -> None:
    # Optional on installations without HA's stream dependencies. Import on the worker.
    import av  # noqa: PLC0415

    size = 0
    files = 0
    final = None

    class Output(io.BytesIO):
        def close(self) -> None:
            nonlocal size, files, final
            if self.closed:
                return
            data = self.getvalue()
            super().close()
            if self.name != INDEX:
                files += 1
                size += len(data)
                if files > MAX_FILES or size > MAX_BYTES:
                    msg = "Recording exceeds the HLS cache limit"
                    raise ValueError(msg)
            elif b"#EXT-X-ENDLIST" in data:
                # libav also writes a trailer on exceptions. Don't publish it yet.
                final = data
                return
            publish(self.name, data)

    def open_file(url: str, _flags: int, _options: dict) -> Output:
        file = Output()
        file.name = url.rsplit("/", 1)[-1]
        if file.name not in (INDEX, INIT) and not SEGMENT.fullmatch(file.name):
            msg = "Unexpected HLS output"
            raise ValueError(msg)
        return file

    options = {
        "hls_time": "1",
        "hls_segment_type": "fmp4",
        "hls_playlist_type": "event",
        "hls_flags": "independent_segments",
        "hls_segment_filename": "memory://media/s%d.m4s",
        # Bridge fragments can contain audio well ahead of the next video keyframe.
        "max_interleave_delta": "0",
    }
    with (
        av.open(
            reader,
            "r",
            format="mp4",
            options={"probesize": "32768", "analyzeduration": "1", "enable_drefs": "0"},
        ) as src,
        av.open(
            "memory://media/index.m3u8",
            "w",
            format="hls",
            options=options,
            io_open=open_file,
        ) as dst,
    ):
        if not src.streams.video or src.streams.video[0].codec_context.name != "h264":
            msg = "Expected an H.264 recording"
            raise ValueError(msg)
        streams = {
            s.index: dst.add_stream_from_template(s)
            for s in src.streams
            if s.type in ("audio", "video")
        }
        for packet in src.demux():
            if packet.dts is not None and packet.stream.index in streams:
                packet.stream = streams[packet.stream.index]
                dst.mux(packet)
    if not final:
        msg = "Missing HLS trailer"
        raise ValueError(msg)
    publish(INDEX, final)


class RecordingHls:
    """One short-lived playback, shared by simultaneous resolves of the same clip."""

    def __init__(self, entry_id: str, sn: str) -> None:
        """Keep the station and recording identifiers out of playback URLs."""
        self.session = secrets.token_urlsafe(18)
        self.entry_id = entry_id
        self.sn = sn
        self.parts: dict[str, bytes] = {}
        self.ready = asyncio.Event()
        self.finished = False

    def _publish(self, name: str, data: bytes) -> None:
        if self.finished:
            return
        self.parts[name] = data
        if name == INDEX and INIT in self.parts and "s0.m4s" in self.parts:
            self.ready.set()

    async def run(self, read: Callable[[int, int], Awaitable[bytes]]) -> None:
        """Publish closed segments and invalidate the event on interruption."""
        loop = asyncio.get_running_loop()
        try:
            await asyncio.to_thread(
                _remux,
                _Reader(read),
                lambda name, data: loop.call_soon_threadsafe(self._publish, name, data),
            )
        except Exception as err:  # noqa: BLE001 - optional libav; retain ordinary MP4 playback
            _LOGGER.debug("Recording HLS unavailable (%s)", type(err).__name__)
        finally:
            self.finished = True
            if not self.ready.is_set() or b"#EXT-X-ENDLIST" not in self.parts.get(
                INDEX, b""
            ):
                self.parts.clear()
            self.ready.set()

    def playlist(self, sign: Callable[[str], str]) -> str:
        """Sign only local output files, never a URL supplied by the bridge."""
        lines = ["#EXTM3U", "#EXT-X-START:TIME-OFFSET=0,PRECISE=YES"]
        for line in self.parts[INDEX].decode("ascii").splitlines()[1:]:
            if line == '#EXT-X-MAP:URI="init.mp4"':
                lines.append(f'#EXT-X-MAP:URI="{sign(INIT)}"')
            elif SEGMENT.fullmatch(line) and line in self.parts:
                lines.append(sign(line))
            elif line.startswith(
                (
                    "#EXT-X-VERSION:",
                    "#EXT-X-TARGETDURATION:",
                    "#EXT-X-MEDIA-SEQUENCE:",
                    "#EXT-X-PLAYLIST-TYPE:",
                    "#EXT-X-INDEPENDENT-SEGMENTS",
                    "#EXTINF:",
                    "#EXT-X-ENDLIST",
                )
            ):
                lines.append(
                    "#EXT-X-TARGETDURATION:1"
                    if line == "#EXT-X-TARGETDURATION:0"
                    else line
                )
        return "\n".join(lines) + "\n"
