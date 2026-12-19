"""
Media source — HomeBase 2 and 3 recordings in the Media panel.

The bridge lists a camera's recordings at
`/recordings/<sn>` and downloads one by name as an mp4 at
`/recording/<sn>/<name>.mp4`. The bridge listens on an address the browser can't
reach, so playback goes through an authenticated view here that fetches the mp4
from the bridge; the media source answers that view's path and Home Assistant
signs it for the player.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import OrderedDict
from datetime import timedelta
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import aiohttp
from aiohttp import web
from homeassistant.components.http.auth import async_sign_path
from homeassistant.components.media_player import BrowseError, MediaClass, MediaType
from homeassistant.components.media_source import (
    BrowseMediaSource,
    MediaSource,
    MediaSourceItem,
    PlayMedia,
    Unresolvable,
)
from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.http import HomeAssistantView, current_request
from homeassistant.util import dt as dt_util

from .const import CONF_HOST, CONF_PORT, DOMAIN
from .recording_hls import INDEX, RecordingHls

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .data import EufySdkConfigEntry

_LOGGER = logging.getLogger(__name__)

MIME_TYPE = "video/mp4"
HLS_URL = "/api/eufy_sdk/recording-hls/{session}/{asset}"
HLS_EXPIRY = timedelta(minutes=15)
THUMBNAIL_URL = "/api/eufy_sdk/recording-thumbnail/{entry_id}/{sn}/{name}.jpg"
MAX_THUMBNAIL_BYTES = 256 * 1024
THUMBNAIL_EXPIRY = timedelta(minutes=15)
# The cipher id is part of the path, not a query: Home Assistant doesn't sign a
# media URL that carries a query string, and an unsigned URL can't play.
RECORDING_URL = "/api/eufy_sdk/recording/{entry_id}/{sn}/{cipher}/{name}.mp4"
# A HomeBase 2 may store the codec as part of the name. A cursor is always bare.
STAMP = re.compile(r"[0-9]{14}")
RECORDING_NAME = re.compile(r"(?:h26[45]_)?([0-9]{14})")
# HomeBase 3 `trigger_type` values.
TRIGGERS = {2: "Motion", 4: "Person"}

LIST_TIMEOUT = aiohttp.ClientTimeout(total=30)
# A download runs over P2P and is muxed by the bridge before it answers.
DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=90)
# Recordings kept for answering ranges; each is a few MB.
KEPT_RECORDINGS = 4
# Ask a bridge that supports it to stream a fragmented MP4 while it muxes.
PROGRESSIVE_HEADER = "X-Eufy-Progressive"
# Copy at most this much per read when relaying a progressive download.
STREAM_CHUNK_BYTES = 64 * 1024
# A single byte range whose first byte is after its last.
INVERTED_RANGE = re.compile(r"bytes=(\d+)-(\d+)")


async def async_get_media_source(hass: HomeAssistant) -> EufySdkMediaSource:
    """Set up the recordings media source and the view that plays them."""
    hass.http.register_view(EufySdkThumbnailView(hass))
    recordings = EufySdkRecordingView(hass)
    hass.http.register_view(EufySdkHlsView(recordings))
    hass.http.register_view(recordings)
    return EufySdkMediaSource(hass, recordings)


def _loaded_entry(hass: HomeAssistant, entry_id: str) -> EufySdkConfigEntry | None:
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None or entry.domain != DOMAIN:
        return None
    if entry.state is not ConfigEntryState.LOADED:
        return None
    return entry


def _cameras(entry: EufySdkConfigEntry) -> dict[str, dict[str, Any]]:
    """Every device of the entry with live video; recordings are per camera."""
    data = entry.runtime_data.coordinator.data or {}
    return {sn: dev for sn, dev in data.items() if dev.get("stream")}


def _bridge_url(entry: EufySdkConfigEntry, path: str) -> str:
    return f"http://{entry.data[CONF_HOST]}:{entry.data[CONF_PORT]}{path}"


def _title(recording: dict[str, Any], *, archive: bool) -> str:
    """Name a recording by its local start time and trigger ("3:04:41 PM · Person")."""
    start = dt_util.parse_datetime(recording.get("start") or "")
    if archive:
        # Some stations report a POSIX TZ rule, not a numeric offset. The
        # filename still supplies a station-local wall clock, not a UTC time.
        stamp = recording["name"][-14:]
        if start:
            label = dt_util.as_local(start).strftime("%Y-%m-%d %H:%M:%S")
        else:
            label = (
                f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} "
                f"{stamp[8:10]}:{stamp[10:12]}:{stamp[12:]}"
            )
    else:
        label = (
            dt_util.as_local(start).strftime("%I:%M:%S %p").lstrip("0")
            if start
            else recording["name"]
        )
    trigger = TRIGGERS.get(recording.get("trigger"))
    return f"{label} · {trigger}" if trigger else label


class EufySdkMediaSource(MediaSource):
    """Each camera's stored recordings, from the station through the bridge."""

    name = "eufy-sdk"

    def __init__(self, hass: HomeAssistant, recordings: EufySdkRecordingView) -> None:
        """Bind to Home Assistant."""
        super().__init__(DOMAIN)
        self._recordings = recordings
        self.hass = hass

    async def async_resolve_media(self, item: MediaSourceItem) -> PlayMedia:
        """Answer a recording's path on the view; Home Assistant signs it."""
        parts = (item.identifier or "").split("/")
        if len(parts) != 4:  # noqa: PLR2004 - entry, camera, cipher, name
            msg = f"Unknown recording: {item.identifier}"
            raise Unresolvable(msg)
        entry_id, sn, cipher, name = parts
        if not (RECORDING_NAME.fullmatch(name) and cipher.isdigit()):
            msg = f"Unknown recording: {item.identifier}"
            raise Unresolvable(msg)
        entry = _loaded_entry(self.hass, entry_id)
        if entry is None or sn not in _cameras(entry):
            msg = "The camera's bridge isn't loaded"
            raise Unresolvable(msg)
        if (
            name.startswith("h264_")
            and item.target_media_player is None
            and _ios_player()
        ):
            playlist = await self._recordings.async_hls(entry, sn, cipher, name)
            if playlist:
                # HA's web player selects its HLS component by this exact MIME type.
                return PlayMedia(playlist, "application/x-mpegURL")
        url = RECORDING_URL.format(entry_id=entry_id, sn=sn, cipher=cipher, name=name)
        return PlayMedia(url, MIME_TYPE)

    async def async_browse_media(self, item: MediaSourceItem) -> BrowseMediaSource:
        """Browse the cameras, or one camera's recordings."""
        if not item.identifier:
            return self._browse_root()
        parts = item.identifier.split("/")
        if len(parts) == 3 and STAMP.fullmatch(parts[2]):  # noqa: PLR2004
            return await self._browse_camera(*parts)
        if len(parts) != 2:  # noqa: PLR2004 - entry, camera
            msg = f"Unknown item: {item.identifier}"
            raise BrowseError(msg)
        return await self._browse_camera(*parts)

    def _browse_root(self) -> BrowseMediaSource:
        """
        List every camera of every loaded bridge, without asking the bridge.

        Only the station knows whether it holds a camera's recordings, so a camera
        on another station is listed too and says so when opened.
        """
        cameras = [
            BrowseMediaSource(
                domain=DOMAIN,
                identifier=f"{entry.entry_id}/{sn}",
                media_class=MediaClass.DIRECTORY,
                media_content_type=MediaType.VIDEO,
                title=dev.get("name") or sn,
                can_play=False,
                can_expand=True,
                children_media_class=MediaClass.VIDEO,
            )
            for entry in self.hass.config_entries.async_loaded_entries(DOMAIN)
            for sn, dev in _cameras(entry).items()
        ]
        return BrowseMediaSource(
            domain=DOMAIN,
            identifier=None,
            media_class=MediaClass.DIRECTORY,
            media_content_type=MediaType.VIDEO,
            title=self.name,
            can_play=False,
            can_expand=True,
            children=sorted(cameras, key=lambda camera: camera.title),
            children_media_class=MediaClass.DIRECTORY,
        )

    async def _browse_camera(
        self, entry_id: str, sn: str, before: str | None = None
    ) -> BrowseMediaSource:
        """List one page, newest first, including a link to the next page if offered."""
        entry = _loaded_entry(self.hass, entry_id)
        camera = _cameras(entry).get(sn) if entry else None
        if entry is None or camera is None:
            msg = "The camera's bridge isn't loaded"
            raise BrowseError(msg)
        title = camera.get("name") or sn
        page = await self._list_recordings(entry, sn, title, before)
        recordings = [
            rec
            for rec in page["recordings"]
            if isinstance(rec, dict)
            and isinstance(rec.get("name"), str)
            and RECORDING_NAME.fullmatch(rec["name"])
            and str(rec.get("cipherId") or 0).isdigit()
        ]
        recordings.sort(key=lambda rec: rec["name"][-14:], reverse=True)
        children = [
            BrowseMediaSource(
                domain=DOMAIN,
                identifier=(
                    f"{entry_id}/{sn}/{int(rec.get('cipherId') or 0)}/{rec['name']}"
                ),
                media_class=MediaClass.VIDEO,
                media_content_type=MIME_TYPE,
                title=_title(rec, archive=page.get("archive") is True),
                thumbnail=(
                    async_sign_path(
                        self.hass,
                        THUMBNAIL_URL.format(
                            entry_id=entry_id, sn=sn, name=rec["name"]
                        ),
                        THUMBNAIL_EXPIRY,
                    )
                    if rec.get("thumbnail") is True
                    else None
                ),
                can_play=True,
                can_expand=False,
            )
            for rec in recordings
        ]
        cursor = page.get("next")
        if (
            isinstance(cursor, str)
            and STAMP.fullmatch(cursor)
            and (not before or cursor < before)
        ):
            children.append(
                BrowseMediaSource(
                    domain=DOMAIN,
                    identifier=f"{entry_id}/{sn}/{cursor}",
                    media_class=MediaClass.DIRECTORY,
                    media_content_type=MediaType.VIDEO,
                    title="Older recordings",
                    can_play=False,
                    can_expand=True,
                )
            )
        return BrowseMediaSource(
            domain=DOMAIN,
            identifier=f"{entry_id}/{sn}" + (f"/{before}" if before else ""),
            media_class=MediaClass.DIRECTORY,
            media_content_type=MediaType.VIDEO,
            title=title,
            can_play=False,
            can_expand=True,
            children=children,
            children_media_class=MediaClass.VIDEO,
        )

    async def _list_recordings(
        self, entry: EufySdkConfigEntry, sn: str, title: str, before: str | None
    ) -> dict[str, Any]:
        """GET the bridge's list for one camera; any failure is a BrowseError."""
        session = async_get_clientsession(self.hass)
        path = f"/recordings/{sn}" + (f"?before={before}" if before else "")
        try:
            async with session.get(
                _bridge_url(entry, path), timeout=LIST_TIMEOUT
            ) as resp:
                if resp.status == HTTPStatus.NOT_FOUND:
                    msg = f"{title} has no recordings stored on a supported HomeBase"
                    raise BrowseError(msg)
                if resp.status != HTTPStatus.OK:
                    msg = (
                        f"The bridge couldn't read {title}'s recordings "
                        f"(HTTP {resp.status})"
                    )
                    raise BrowseError(msg)
                body = await resp.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as err:
            msg = f"Couldn't reach the eufy-sdk bridge: {err}"
            raise BrowseError(msg) from err
        recordings = body.get("recordings") if isinstance(body, dict) else None
        if not isinstance(recordings, list):
            msg = f"The bridge answered {title}'s recordings without a list"
            raise BrowseError(msg)
        return body


class EufySdkThumbnailView(HomeAssistantView):
    """Proxy only a listed camera's small JPEG, never a caller-supplied path."""

    url = THUMBNAIL_URL
    name = "api:eufy_sdk:recording_thumbnail"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        """Bind to Home Assistant."""
        self.hass = hass

    async def get(
        self, _request: web.Request, entry_id: str, sn: str, name: str
    ) -> web.Response:
        """Serve a scoped preview without opening a stream or downloading a clip."""
        if not RECORDING_NAME.fullmatch(name) or not re.fullmatch(
            r"[a-zA-Z0-9_-]+", sn
        ):
            return web.Response(status=HTTPStatus.BAD_REQUEST)
        entry = _loaded_entry(self.hass, entry_id)
        if entry is None or sn not in _cameras(entry):
            return web.Response(status=HTTPStatus.NOT_FOUND)
        url = _bridge_url(entry, f"/recording-thumbnail/{sn}/{name}.jpg")
        return await self._download(url)

    async def _download(self, url: str) -> web.Response:
        """Reject redirects and oversized or invalid JPEG replies."""
        session = async_get_clientsession(self.hass)
        try:
            async with session.get(
                url, timeout=LIST_TIMEOUT, allow_redirects=False
            ) as resp:
                if resp.status == HTTPStatus.NOT_FOUND:
                    return web.Response(status=HTTPStatus.NOT_FOUND)
                if (
                    resp.status != HTTPStatus.OK
                    or resp.content_type != "image/jpeg"
                    or not resp.content_length
                    or resp.content_length > MAX_THUMBNAIL_BYTES
                ):
                    return web.Response(status=HTTPStatus.BAD_GATEWAY)
                jpeg = await resp.content.readexactly(resp.content_length)
        except (aiohttp.ClientError, TimeoutError, asyncio.IncompleteReadError):
            return web.Response(status=HTTPStatus.BAD_GATEWAY)
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            return web.Response(status=HTTPStatus.BAD_GATEWAY)
        return web.Response(
            body=jpeg,
            content_type="image/jpeg",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    head = get


class _Download:
    """One in-flight bridge download, shared by every request for the clip."""

    def __init__(self) -> None:
        self.body: bytes | bytearray = b""
        self.started = time.monotonic()
        self.done = False
        self.error_status: HTTPStatus | None = None
        self.content_length: int | None = None
        self.condition = asyncio.Condition()
        self.task: asyncio.Task[None] | None = None

    async def read(self, offset: int, size: int) -> bytes:
        """Follow this download without consuming another player's bytes."""
        async with self.condition:
            await self.condition.wait_for(lambda: offset < len(self.body) or self.done)
            if self.error_status:
                msg = "Recording download interrupted"
                raise OSError(msg)
            return bytes(self.body[offset : offset + size])


def _ios_player() -> bool:
    """Identify the mobile WebKit player, including iPad's desktop user agent."""
    request = current_request.get()
    if request is None:
        return False
    agent = request.headers.get("User-Agent", "").lower()
    return any(token in agent for token in ("iphone", "ipad", "ipod")) or (
        "applewebkit" in agent and "macintosh" in agent and "mobile/" in agent
    )


def _is_safari_or_webkit(request: web.Request) -> bool:
    """Whether the player is Safari/WebKit, which keeps the whole-file path."""
    agent = request.headers.get("User-Agent", "").lower()
    if any(token in agent for token in ("iphone", "ipad", "ipod", "crios/", "fxios/")):
        return True
    if "applewebkit" not in agent:
        return False
    return not any(
        token in agent
        for token in ("chrome/", "chromium/", "edg/", "edga/", "edgios/", "opr/")
    )


def _wants_progressive(request: web.Request) -> bool:
    """Tell whether a fresh GET at the start can stream progressively."""
    if request.method != "GET" or _is_safari_or_webkit(request):
        return False
    wanted = request.headers.get("Range")
    return wanted is None or wanted.strip().lower() == "bytes=0-"


class EufySdkRecordingView(HomeAssistantView):
    """
    Play one recording: fetch its mp4 from the bridge and answer it here.

    The bridge answers the whole file at once and doesn't take a Range header,
    while Safari won't play a video it can't request in ranges. So the view keeps
    the last few recordings it fetched and answers ranges from them. Requests for
    a recording still downloading wait on that download, and each bridge runs one
    download at a time, since every download wakes the station's P2P session.

    Other browsers asking for an untouched clip from the start get progressive
    fragmented MP4 when the bridge offers it: that request alone sends the
    bridge `X-Eufy-Progressive: 1`, and the response streams each chunk as it
    arrives. The download still runs to completion in the background, so a
    client that disconnects doesn't abort it and ranges during or after filling
    see the same bytes from the completed clip.
    """

    url = RECORDING_URL
    name = "api:eufy_sdk:recording"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        """Bind to Home Assistant."""
        self.hass = hass
        self._kept: OrderedDict[str, bytes] = OrderedDict()
        self._pending: dict[str, _Download] = {}
        self._bridges: dict[str, asyncio.Semaphore] = {}
        self.events: dict[str, RecordingHls] = {}

    async def async_hls(
        self, entry: EufySdkConfigEntry, sn: str, cipher: str, name: str
    ) -> str | None:
        """Resolve early on the first independent segment, or fall back to MP4."""
        key = f"{entry.entry_id}/{sn}/{cipher}/{name}"
        if key in self._kept:
            return None
        state = self._start(entry, sn, cipher, name, key, progressive=True)
        async with state.condition:
            await state.condition.wait_for(lambda: state.body or state.done)
            if state.error_status:
                msg = "The bridge couldn't download this recording"
                raise Unresolvable(msg)
            if state.content_length is not None or state.done:
                return None
        event = self.events.get(key)
        if event is None:
            if len(self.events) >= KEPT_RECORDINGS:
                oldest = next((k for k, v in self.events.items() if v.finished), None)
                if oldest is None:
                    return None
                del self.events[oldest]
            event = self.events[key] = RecordingHls(entry.entry_id, sn)
            self.hass.async_create_background_task(
                self._remux(key, state, event), "eufy_sdk recording HLS"
            )
        await event.ready.wait()
        if state.error_status:
            msg = "Recording download interrupted"
            raise Unresolvable(msg)
        if INDEX not in event.parts:
            return None
        return HLS_URL.format(session=event.session, asset=INDEX)

    async def _remux(self, key: str, state: _Download, event: RecordingHls) -> None:
        await event.run(state.read)
        if not event.parts:
            self._expire(key, event.session)
        else:
            asyncio.get_running_loop().call_later(
                HLS_EXPIRY.total_seconds(), self._expire, key, event.session
            )

    def _expire(self, key: str, session: str) -> None:
        event = self.events.get(key)
        if event is not None and event.session == session:
            del self.events[key]

    async def get(
        self,
        request: web.Request,
        entry_id: str,
        sn: str,
        cipher: str,
        name: str,
    ) -> web.StreamResponse:
        """Answer the recording, or the part of it the player asked for."""
        if not (RECORDING_NAME.fullmatch(name) and cipher.isdigit()):
            return web.Response(status=HTTPStatus.BAD_REQUEST)
        entry = _loaded_entry(self.hass, entry_id)
        if entry is None or sn not in _cameras(entry):
            return web.Response(status=HTTPStatus.NOT_FOUND)
        key = f"{entry.entry_id}/{sn}/{cipher}/{name}"
        if key in self._kept:
            self._kept.move_to_end(key)
            return _answer(request, self._kept[key])
        progressive = _wants_progressive(request)
        state = self._start(entry, sn, cipher, name, key, progressive=progressive)
        if progressive:
            # Old bridges send a length. Wait for the complete file in that case.
            async with state.condition:
                await state.condition.wait_for(lambda: state.body or state.done)
                stream = state.content_length is None and not state.error_status
            if stream:
                return await self._stream(request, state)
        async with state.condition:
            await state.condition.wait_for(lambda: state.done)
            if state.error_status is not None:
                return web.Response(status=state.error_status)
            return _answer(request, bytes(state.body))

    # HEAD answers the same headers; aiohttp leaves the body out.
    head = get

    async def _stream(
        self, request: web.Request, state: _Download
    ) -> web.StreamResponse:
        """Relay chunks as they land, without holding a response per client copy."""
        response = web.StreamResponse(
            status=HTTPStatus.OK,
            headers={
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, no-store",
                "Content-Type": MIME_TYPE,
                "X-Content-Type-Options": "nosniff",
            },
        )
        response.enable_chunked_encoding()
        await response.prepare(request)
        offset = 0
        try:
            while True:
                async with state.condition:
                    await state.condition.wait_for(
                        lambda offset=offset: offset < len(state.body) or state.done
                    )
                    if state.done and offset >= len(state.body):
                        break
                    chunk = bytes(state.body[offset : offset + STREAM_CHUNK_BYTES])
                if not offset:
                    _LOGGER.debug(
                        "Progressive recording started after %.0f ms",
                        (time.monotonic() - state.started) * 1000,
                    )
                await response.write(chunk)
                offset += len(chunk)
        except (ConnectionError, OSError):
            # The browser went away; the background download keeps filling cache.
            return response
        if state.error_status is not None:
            # Don't finish a truncated body with a clean chunked terminator.
            if request.transport is not None:
                request.transport.close()
            return response
        try:
            await response.write_eof()
        except (ConnectionError, OSError):
            return response
        _LOGGER.debug(
            "Progressive recording sent in %.0f ms",
            (time.monotonic() - state.started) * 1000,
        )
        return response

    def _start(  # noqa: PLR0913
        self,
        entry: EufySdkConfigEntry,
        sn: str,
        cipher: str,
        name: str,
        key: str,
        *,
        progressive: bool,
    ) -> _Download:
        """Join an in-flight download, or start one shared background task."""
        state = self._pending.get(key)
        if state is not None and not state.done:
            return state
        state = _Download()
        self._pending[key] = state
        # Its own task, so a player that leaves doesn't cancel it for the others.
        task = self.hass.async_create_background_task(
            self._fetch(entry, sn, cipher, name, key, state, progressive),
            f"eufy_sdk recording {key}",
        )
        state.task = task
        task.add_done_callback(lambda _: self._forget(key, state))
        return state

    def _forget(self, key: str, state: _Download) -> None:
        if self._pending.get(key) is state:
            del self._pending[key]

    async def _fetch(  # noqa: PLR0913
        self,
        entry: EufySdkConfigEntry,
        sn: str,
        cipher: str,
        name: str,
        key: str,
        state: _Download,
        progressive: bool,  # noqa: FBT001
    ) -> None:
        """Download one recording, one at a time per bridge, and keep it."""
        bridge = self._bridges.setdefault(entry.entry_id, asyncio.Semaphore())
        session = async_get_clientsession(self.hass)
        url = _bridge_url(entry, f"/recording/{sn}/{name}.mp4?cipher={cipher}")
        headers = {PROGRESSIVE_HEADER: "1"} if progressive else None
        try:
            async with (
                bridge,
                session.get(
                    url,
                    timeout=DOWNLOAD_TIMEOUT,
                    headers=headers,
                    allow_redirects=False,
                ) as resp,
            ):
                if resp.status == HTTPStatus.NOT_FOUND:
                    await self._fail(state, HTTPStatus.NOT_FOUND)
                    return
                if resp.status != HTTPStatus.OK:
                    _LOGGER.warning(
                        "The bridge couldn't download recording %s of %s (HTTP %s)",
                        name,
                        sn,
                        resp.status,
                    )
                    await self._fail(state, HTTPStatus.BAD_GATEWAY)
                    return
                if resp.content_type != MIME_TYPE:
                    await self._fail(state, HTTPStatus.BAD_GATEWAY)
                    return
                state.content_length = resp.content_length
                body = bytearray()
                state.body = body
                async for chunk in resp.content.iter_chunked(STREAM_CHUNK_BYTES):
                    async with state.condition:
                        body.extend(chunk)
                        state.condition.notify_all()
            if not state.body:
                await self._fail(state, HTTPStatus.BAD_GATEWAY)
                return
            await self._finish(state, key)
            _LOGGER.debug(
                "Downloaded recording in %.0f ms (%d bytes)",
                (time.monotonic() - state.started) * 1000,
                len(state.body),
            )
        except (aiohttp.ClientError, TimeoutError) as err:
            _LOGGER.warning(
                "Couldn't download recording %s of %s from the bridge: %s",
                name,
                sn,
                err,
            )
        finally:
            # Wake all waiters even on cancellation or unexpected bridge errors.
            if not state.done:
                await self._fail(state, HTTPStatus.BAD_GATEWAY)

    async def _finish(self, state: _Download, key: str) -> None:
        """Keep a complete recording, never a partial one."""
        async with state.condition:
            body = bytes(state.body)
            state.body = body
            self._kept[key] = body
            while len(self._kept) > KEPT_RECORDINGS:
                self._kept.popitem(last=False)
            state.done = True
            state.condition.notify_all()

    async def _fail(self, state: _Download, status: HTTPStatus) -> None:
        """Tell waiters the download failed and release any partial bytes."""
        async with state.condition:
            state.error_status = status
            state.body = b""
            state.done = True
            state.condition.notify_all()


class EufySdkHlsView(HomeAssistantView):
    """Serve existing in-memory segments only; this view cannot open a recording."""

    url = HLS_URL
    name = "api:eufy_sdk:recording_hls"
    requires_auth = True

    def __init__(self, recordings: EufySdkRecordingView) -> None:
        """Share the MP4 view's bounded cache of playback sessions."""
        self._recordings = recordings

    async def get(self, request: web.Request, session: str, asset: str) -> web.Response:
        """Validate the camera on every request, including playlist refreshes."""
        event = next(
            (e for e in self._recordings.events.values() if e.session == session), None
        )
        if event is None or asset not in event.parts:
            return web.Response(status=HTTPStatus.NOT_FOUND)
        hass = self._recordings.hass
        entry = _loaded_entry(hass, event.entry_id)
        if entry is None or event.sn not in _cameras(entry):
            return web.Response(status=HTTPStatus.NOT_FOUND)
        if asset == INDEX:

            def sign(part: str) -> str:
                path = HLS_URL.format(session=session, asset=part)
                return async_sign_path(hass, path, HLS_EXPIRY)

            response = web.Response(
                text=event.playlist(sign), content_type="application/vnd.apple.mpegurl"
            )
        else:
            response = _answer(request, event.parts[asset])
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    head = get


def _answer(request: web.Request, body: bytes) -> web.Response:
    """Answer the whole mp4, or the byte range the request names."""
    headers = {"Accept-Ranges": "bytes"}
    try:
        wanted = request.http_range
    except ValueError:
        inverted = INVERTED_RANGE.fullmatch(request.headers.get("Range", ""))
        if inverted and int(inverted[1]) > int(inverted[2]):
            return web.Response(
                status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                headers={"Content-Range": f"bytes */{len(body)}"},
            )
        wanted = slice(None)  # any other malformed Range may be ignored (RFC 9110 14.2)
    if wanted.start is None and wanted.stop is None:
        return web.Response(body=body, content_type=MIME_TYPE, headers=headers)
    start, stop, _ = wanted.indices(len(body))
    if start >= stop:
        return web.Response(
            status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
            headers={"Content-Range": f"bytes */{len(body)}"},
        )
    headers["Content-Range"] = f"bytes {start}-{stop - 1}/{len(body)}"
    return web.Response(
        status=HTTPStatus.PARTIAL_CONTENT,
        body=body[start:stop],
        content_type=MIME_TYPE,
        headers=headers,
    )
