# ruff: noqa: D100, D101, D102, D107, INP001, PT009, PT027

import asyncio
import io
import socket
import unittest
import zoneinfo
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

import aiohttp
import av
from aiohttp import web
from aiohttp.test_utils import TestServer, make_mocked_request
from homeassistant.components.media_player import BrowseError
from homeassistant.components.media_source import MediaSourceItem, Unresolvable
from homeassistant.config_entries import ConfigEntryState
from homeassistant.util import dt as dt_util

from custom_components.eufy_sdk import media_source
from custom_components.eufy_sdk.const import DOMAIN

CAM = "T8000P0000000001"
DOORBELL = "T8000P0000000002"
SENSOR = "T8900P0000000003"
OTHER_CAM = "T8000P0000000004"
MP4 = b"\x00\x00\x00\x18ftypmp42" + bytes(range(200))
FRAGMENTED = b"\x00\x00\x00\x1cftypiso5" + bytes(range(180, 0, -1))
CHROME_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)
SAFARI_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15"
)
IOS_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1"
)

# The bridge's list for CAM, deliberately not newest first, with a row a newer
# bridge might add that isn't a recording.
RECORDINGS = [
    {
        "name": "20260101010500",
        "cipherId": 0,
        "start": "2026-01-01T17:05:00.000Z",
        "trigger": 2,
    },
    {
        "name": "20260101020041",
        "cipherId": 0,
        "start": "2026-01-01T18:00:41.000Z",
        "trigger": 4,
    },
    {"name": "not-a-stamp", "cipherId": 0, "start": "2026-01-01T19:00:00.000Z"},
    {
        "name": "20260101003000",
        "cipherId": 3,
        "start": "2026-01-01T08:30:00.000Z",
        "trigger": 9,
    },
    {"name": "20260101004000", "cipherId": "x", "start": "2026-01-01T08:40:00.000Z"},
]


def _test_clip() -> bytes:
    """Six independent GOPs, no camera or external ffmpeg executable needed."""
    buffer = io.BytesIO()
    with av.open(
        buffer,
        "w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
    ) as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width = stream.height = 160
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "g": "10", "sc_threshold": "0"}
        for i in range(60):
            frame = av.VideoFrame(160, 160, "yuv420p")
            for plane in frame.planes:
                plane.update(
                    (bytes(range(256))[i:] + bytes(range(i)))
                    * (plane.buffer_size // 256)
                    + bytes(plane.buffer_size % 256)
                )
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return buffer.getvalue()


class FakeBridge:
    """The bridge's recording routes, answering what each test sets."""

    def __init__(self) -> None:
        self.jpeg = b"\xff\xd8test\xff\xd9"
        self.page = {"recordings": RECORDINGS}
        self.list_status = HTTPStatus.OK
        self.mp4_status = HTTPStatus.OK
        self.requests: list[str] = []
        self.recording_headers: list[dict[str, str]] = []
        self.progressive_supported = False
        self.progressive_body = FRAGMENTED
        self.cut = 24
        self.fail_stream = False
        self.first_chunk_sent = asyncio.Event()
        # A camera's downloads wait here until the test lets them finish.
        self.gates: dict[str, asyncio.Event] = {}
        self.mid_gates: dict[str, asyncio.Event] = {}
        self.downloading = asyncio.Event()
        app = web.Application()
        app.router.add_get("/recordings/{sn}", self._list)
        app.router.add_get("/recording/{sn}/{name}", self._mp4)
        app.router.add_get("/recording-thumbnail/{sn}/{name}", self._thumbnail)
        self.server = TestServer(app)

    async def _thumbnail(self, request: web.Request) -> web.Response:
        self.requests.append(str(request.rel_url))
        if self.jpeg is None:
            return web.Response(status=HTTPStatus.NOT_FOUND)
        return web.Response(body=self.jpeg, content_type="image/jpeg")

    async def _list(self, request: web.Request) -> web.Response:
        self.requests.append(str(request.rel_url))
        if self.list_status != HTTPStatus.OK:
            return web.json_response({"error": "nope"}, status=self.list_status)
        return web.json_response(self.page)

    async def _mp4(self, request: web.Request) -> web.Response:
        self.requests.append(str(request.rel_url))
        self.recording_headers.append(dict(request.headers))
        self.downloading.set()
        sn = request.match_info["sn"]
        gate = self.gates.get(sn)
        if gate:
            await gate.wait()
        if self.mp4_status != HTTPStatus.OK:
            return web.json_response(
                {"error": "nope", "reason": "no-data"}, status=self.mp4_status
            )
        if (
            request.headers.get("X-Eufy-Progressive") == "1"
            and self.progressive_supported
        ):
            return await self._progressive_mp4(request, sn)
        return web.Response(body=MP4, content_type="video/mp4")

    async def _progressive_mp4(self, request: web.Request, sn: str) -> web.Response:
        body = self.progressive_body
        cut = min(self.cut, len(body))
        response = web.StreamResponse(
            status=HTTPStatus.OK, headers={"Content-Type": "video/mp4"}
        )
        await response.prepare(request)
        await response.write(body[:cut])
        self.first_chunk_sent.set()
        mid_gate = self.mid_gates.get(sn)
        if mid_gate:
            await mid_gate.wait()
        if self.fail_stream:
            request.transport.close()
            return response
        await response.write(body[cut:])
        await response.write_eof()
        return response


def _entry(entry_id: str, port: int, devices: dict) -> SimpleNamespace:
    return SimpleNamespace(
        entry_id=entry_id,
        domain=DOMAIN,
        state=ConfigEntryState.LOADED,
        data={"host": "127.0.0.1", "port": port},
        runtime_data=SimpleNamespace(coordinator=SimpleNamespace(data=devices)),
    )


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class MediaSourceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.bridge = FakeBridge()
        await self.bridge.server.start_server()
        self.session = aiohttp.ClientSession()
        patcher = patch.object(
            media_source, "async_get_clientsession", return_value=self.session
        )
        patcher.start()
        self.addAsyncCleanup(self.session.close)
        self.addAsyncCleanup(self.bridge.server.close)
        self.addCleanup(patcher.stop)

        zone = dt_util.get_default_time_zone()
        dt_util.set_default_time_zone(zoneinfo.ZoneInfo("America/Los_Angeles"))
        self.addCleanup(dt_util.set_default_time_zone, zone)

        port = self.bridge.server.port
        self.entry = _entry(
            "entry_a",
            port,
            {
                CAM: {"sn": CAM, "name": "Garden", "stream": f"/stream/{CAM}"},
                SENSOR: {"sn": SENSOR, "name": "Front door sensor"},
            },
        )
        self.other = _entry(
            "entry_b",
            port,
            {OTHER_CAM: {"sn": OTHER_CAM, "name": "Driveway", "stream": "/s"}},
        )
        entries = {e.entry_id: e for e in (self.entry, self.other)}
        self.hass = Mock()
        tasks = self.hass.async_create_background_task
        tasks.side_effect = lambda coro, _name, **_kw: asyncio.ensure_future(coro)
        self.hass.config_entries.async_get_entry.side_effect = entries.get
        self.hass.config_entries.async_loaded_entries.return_value = list(
            entries.values()
        )
        self.source = await media_source.async_get_media_source(self.hass)
        self.view = self.hass.http.register_view.call_args.args[0]

    def _item(self, identifier: str | None) -> MediaSourceItem:
        return MediaSourceItem(self.hass, DOMAIN, identifier or "", None)

    async def _get(
        self, path: str, headers: dict | None = None, method: str = "GET"
    ) -> web.Response:
        """Route `path` as Home Assistant registers the view, then call it."""
        app = web.Application()
        app.router.add_route(method, self.view.url, lambda _: web.Response())
        request = make_mocked_request(method, path, headers=headers or {}, app=app)
        match = await app.router.resolve(request)
        handler = self.view.get if method == "GET" else self.view.head
        return await handler(request, **match)

    async def _live_url(self, name: str, cipher: str = "0") -> str:
        """Serve the view on a real socket so streaming can be read chunk by chunk."""
        app = web.Application()

        async def handler(request: web.Request) -> web.StreamResponse:
            match = request.match_info
            return await self.view.get(
                request,
                match["entry_id"],
                match["sn"],
                match["cipher"],
                match["name"],
            )

        app.router.add_get(media_source.RECORDING_URL, handler)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return str(
            server.make_url(
                f"/api/eufy_sdk/recording/entry_a/{CAM}/{cipher}/{name}.mp4"
            )
        )

    async def test_root_lists_cameras_of_every_bridge_without_asking_one(self) -> None:
        root = await self.source.async_browse_media(self._item(None))
        self.assertEqual(
            [(child.title, child.identifier) for child in root.children],
            [("Driveway", f"entry_b/{OTHER_CAM}"), ("Garden", f"entry_a/{CAM}")],
        )
        self.assertTrue(all(child.can_expand for child in root.children))
        self.assertEqual(self.bridge.requests, [])

    async def test_camera_lists_todays_recordings_newest_first(self) -> None:
        folder = await self.source.async_browse_media(self._item(f"entry_a/{CAM}"))
        self.assertEqual(self.bridge.requests, [f"/recordings/{CAM}"])
        self.assertEqual(folder.title, "Garden")
        self.assertEqual(
            [(child.title, child.identifier) for child in folder.children],
            [
                ("10:00:41 AM · Person", f"entry_a/{CAM}/0/20260101020041"),
                ("9:05:00 AM · Motion", f"entry_a/{CAM}/0/20260101010500"),
                ("12:30:00 AM", f"entry_a/{CAM}/3/20260101003000"),
            ],
        )
        self.assertTrue(all(child.can_play for child in folder.children))
        self.assertEqual(
            {child.media_content_type for child in folder.children}, {"video/mp4"}
        )

    async def test_signed_thumbnail_is_lazy_and_scoped_to_the_camera(self) -> None:
        name = "h264_20260102143400"
        self.bridge.page = {
            "archive": True,
            "recordings": [
                {"name": name, "thumbnail": True},
                {"name": "20260102022400", "thumbnail": "https://example.invalid/"},
            ],
        }
        path = f"/api/eufy_sdk/recording-thumbnail/entry_a/{CAM}/{name}.jpg"
        with patch.object(
            media_source, "async_sign_path", return_value=path + "?authSig=test"
        ) as sign:
            folder = await self.source.async_browse_media(self._item(f"entry_a/{CAM}"))
        sign.assert_called_once_with(self.hass, path, media_source.THUMBNAIL_EXPIRY)
        self.assertEqual(folder.children[0].thumbnail, path + "?authSig=test")
        self.assertIsNone(folder.children[1].thumbnail)
        self.assertEqual(self.bridge.requests, [f"/recordings/{CAM}"])
        view = self.hass.http.register_view.call_args_list[0].args[0]
        self.assertTrue(view.requires_auth)
        request = make_mocked_request("GET", path)
        for camera, recording, expected in [
            (OTHER_CAM, name, 404),
            (SENSOR, name, 404),
            (CAM, "../bad", 400),
        ]:
            resp = await view.get(request, "entry_a", camera, recording)
            self.assertEqual(resp.status, expected)
        self.assertEqual(len(self.bridge.requests), 1)
        resp = await view.get(request, "entry_a", CAM, name)
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.body, self.bridge.jpeg)
        self.assertEqual(resp.content_type, "image/jpeg")
        self.assertEqual(
            self.bridge.requests[-1], f"/recording-thumbnail/{CAM}/{name}.jpg"
        )
        for bad in [b"not jpeg", b"x" * (media_source.MAX_THUMBNAIL_BYTES + 1)]:
            self.bridge.jpeg = bad
            resp = await view.get(request, "entry_a", CAM, name)
            self.assertEqual(resp.status, 502)
        self.bridge.jpeg = None
        resp = await view.get(request, "entry_a", CAM, name)
        self.assertEqual(resp.status, 404)

    async def test_homebase2_page_and_playback_preserve_codec_and_date(self) -> None:
        key = f"entry_a/{CAM}"
        self.bridge.page = {
            "archive": True,
            "recordings": [
                {"name": "h265_20260101235959", "cipherId": 2},
                {"name": "h264_20260102143400", "cipherId": 7, "trigger": 4},
                {"name": "20260102022400", "cipherId": 1},
                {"name": "h266_20260102002400"},
                {"name": "h264_20260102002400.dat"},
            ],
            "next": "20260101235959",
        }
        folder = await self.source.async_browse_media(self._item(key))
        self.assertEqual(
            [x.title for x in folder.children],
            [
                "2026-01-02 14:34:00 · Person",
                "2026-01-02 02:24:00",
                "2026-01-01 23:59:59",
                "Older recordings",
            ],
        )
        first, *_, older = folder.children
        self.assertTrue(older.can_expand)
        self.assertFalse(older.can_play)
        self.assertEqual(first.identifier, f"{key}/7/h264_20260102143400")
        play = await self.source.async_resolve_media(self._item(first.identifier))
        self.assertNotIn("?", play.url)
        resp = await self._get(play.url, {"Range": "bytes=0-9"})
        self.assertEqual(resp.status, 206)
        self.assertEqual(resp.body, MP4[:10])
        self.assertEqual(
            self.bridge.requests[-1],
            f"/recording/{CAM}/h264_20260102143400.mp4?cipher=7",
        )
        self.bridge.page = {"recordings": [], "next": "20260101235959"}
        page = await self.source.async_browse_media(self._item(older.identifier))
        self.assertEqual(
            self.bridge.requests[-1], f"/recordings/{CAM}?before=20260101235959"
        )
        self.assertEqual(page.identifier, older.identifier)
        self.assertEqual(page.children, [])

    async def test_homebase2_pages_without_matching_camera_and_invalid_cursor(
        self,
    ) -> None:
        key = f"entry_a/{CAM}"
        self.bridge.page = {"recordings": [], "next": "20260101120000"}
        page = await self.source.async_browse_media(self._item(key))
        self.assertEqual(page.children[0].identifier, f"{key}/20260101120000")
        with self.assertRaises(BrowseError):
            await self.source.async_browse_media(
                self._item(f"{key}/20260101120000?other")
            )
        self.assertEqual(len(self.bridge.requests), 1)

    async def test_resolve_answers_the_views_path_without_a_query(self) -> None:
        played = await self.source.async_resolve_media(
            self._item(f"entry_a/{CAM}/3/20260101003000")
        )
        self.assertEqual(
            played.url, f"/api/eufy_sdk/recording/entry_a/{CAM}/3/20260101003000.mp4"
        )
        self.assertEqual(played.mime_type, "video/mp4")
        self.assertTrue(self.view.requires_auth)

    async def test_resolve_refuses_unknown_items(self) -> None:
        for identifier in (
            f"entry_a/{CAM}/0/../../x",
            f"entry_a/{CAM}/0/2026",
            f"entry_a/{CAM}/0/h264_20260101003000.dat",
            f"entry_a/{CAM}/0/h263_20260101003000",
            f"entry_a/{SENSOR}/0/20260101003000",
            f"gone/{CAM}/0/20260101003000",
            f"entry_a/{CAM}",
        ):
            with (
                self.subTest(identifier=identifier),
                self.assertRaises(Unresolvable),
            ):
                await self.source.async_resolve_media(self._item(identifier))

    async def test_browse_errors_are_browse_errors(self) -> None:
        cases = [
            (404, "no recordings stored on a supported HomeBase"),
            (502, "couldn't read Garden's recordings (HTTP 502)"),
        ]
        for status, message in cases:
            self.bridge.list_status = status
            with self.subTest(status=status), self.assertRaises(BrowseError) as err:
                await self.source.async_browse_media(self._item(f"entry_a/{CAM}"))
            self.assertIn(message, str(err.exception))

    async def test_unreachable_bridge_or_unknown_camera_is_a_browse_error(
        self,
    ) -> None:
        self.entry.data["port"] = _closed_port()
        for identifier in (f"entry_a/{CAM}", f"entry_a/{SENSOR}", f"gone/{CAM}"):
            with self.subTest(identifier=identifier), self.assertRaises(BrowseError):
                await self.source.async_browse_media(self._item(identifier))

    async def test_view_answers_the_bridges_mp4(self) -> None:
        resp = await self._get(
            f"/api/eufy_sdk/recording/entry_a/{CAM}/3/20260101003000.mp4"
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.content_type, "video/mp4")
        self.assertEqual(resp.body, MP4)
        self.assertEqual(
            self.bridge.requests, [f"/recording/{CAM}/20260101003000.mp4?cipher=3"]
        )

    async def test_view_answers_ranges_from_one_download(self) -> None:
        path = f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4"
        first = await self._get(path, {"Range": "bytes=0-1"})
        rest = await self._get(path, {"Range": "bytes=2-"})
        self.assertEqual((first.status, first.body), (206, MP4[:2]))
        self.assertEqual(first.headers["Content-Range"], f"bytes 0-1/{len(MP4)}")
        self.assertEqual((rest.status, rest.body), (206, MP4[2:]))
        self.assertEqual(len(self.bridge.requests), 1)
        past = await self._get(path, {"Range": f"bytes={len(MP4)}-"})
        self.assertEqual(past.status, 416)
        inverted = await self._get(path, {"Range": "bytes=10-5"})
        self.assertEqual(inverted.status, 416)
        self.assertEqual(inverted.headers["Content-Range"], f"bytes */{len(MP4)}")
        several = await self._get(path, {"Range": "bytes=0-1,4-5"})
        self.assertEqual((several.status, several.body), (200, MP4))

    async def test_view_answers_head_with_the_gets_headers(self) -> None:
        path = f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4"
        resp = await self._get(path, method="HEAD")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers["Accept-Ranges"], "bytes")
        self.assertEqual(resp.content_type, "video/mp4")
        self.assertEqual(resp.content_length, len(MP4))

    async def test_one_slow_camera_doesnt_hold_up_another(self) -> None:
        gate = self.bridge.gates[CAM] = asyncio.Event()
        slow = asyncio.ensure_future(
            self._get(f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4")
        )
        same = asyncio.ensure_future(
            self._get(f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4")
        )
        await asyncio.wait_for(self.bridge.downloading.wait(), 2)
        other = await asyncio.wait_for(
            self._get(
                f"/api/eufy_sdk/recording/entry_b/{OTHER_CAM}/0/20260101003000.mp4"
            ),
            2,
        )
        self.assertEqual(other.status, 200)
        self.assertFalse(slow.done())
        gate.set()
        self.assertEqual([(await slow).status, (await same).status], [200, 200])
        self.assertEqual(
            self.bridge.requests.count(f"/recording/{CAM}/20260101003000.mp4?cipher=0"),
            1,
        )  # the second player waited on the first download

    async def test_kept_recordings_survive_playing_another(self) -> None:
        garden = f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4"
        driveway = f"/api/eufy_sdk/recording/entry_b/{OTHER_CAM}/0/20260101003000.mp4"
        for path in (garden, driveway, garden):
            self.assertEqual((await self._get(path)).status, 200)
        self.assertEqual(len(self.bridge.requests), 2)

    async def test_progressive_chrome_streams_bytes_before_bridge_eof(self) -> None:
        self.bridge.progressive_supported = True
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        name = "20260101093000"
        url = await self._live_url(name)
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.content_type, "video/mp4")
        self.assertNotIn("Content-Length", resp.headers)
        self.assertIn("chunked", resp.headers.get("Transfer-Encoding", "").lower())
        first = await asyncio.wait_for(
            resp.content.readexactly(min(24, len(FRAGMENTED))), 2
        )
        self.assertEqual(first, FRAGMENTED[: len(first)])
        self.assertFalse(gate.is_set())
        self.assertTrue(self.bridge.first_chunk_sent.is_set())
        self.assertEqual(
            self.bridge.recording_headers[-1].get("X-Eufy-Progressive"), "1"
        )
        self.assertEqual(len(self.bridge.requests), 1)
        gate.set()
        rest = await asyncio.wait_for(resp.read(), 2)
        self.assertEqual(first + rest, FRAGMENTED)
        # The completed clip is cached from the same fragmented representation.
        cached = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(cached.status, 200)
        self.assertEqual(cached.content_length, len(FRAGMENTED))
        self.assertEqual(await cached.read(), FRAGMENTED)
        self.assertEqual(len(self.bridge.requests), 1)

    async def test_progressive_accepts_the_open_ended_initial_range(self) -> None:
        self.bridge.progressive_supported = True
        url = await self._live_url("20260101093100")
        resp = await self.session.get(
            url,
            headers={"User-Agent": CHROME_UA, "Range": "bytes=0-"},
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual(await resp.read(), FRAGMENTED)
        self.assertEqual(
            self.bridge.recording_headers[-1].get("X-Eufy-Progressive"), "1"
        )

    async def test_safari_and_webkit_keep_the_whole_mp4_path(self) -> None:
        self.bridge.progressive_supported = True
        for index, agent in enumerate((SAFARI_UA, IOS_UA)):
            name = f"20260101093{index}00"
            resp = await self._get(
                f"/api/eufy_sdk/recording/entry_a/{CAM}/0/{name}.mp4",
                {"User-Agent": agent},
            )
            self.assertEqual((resp.status, resp.body), (200, MP4))
            self.assertNotIn("X-Eufy-Progressive", self.bridge.recording_headers[-1])

    async def test_head_and_finite_or_nonzero_ranges_keep_whole_download(self) -> None:
        self.bridge.progressive_supported = True
        cases = [
            ("20260101094100", {"User-Agent": CHROME_UA, "Range": "bytes=0-5"}, "GET"),
            ("20260101094200", {"User-Agent": CHROME_UA, "Range": "bytes=1-"}, "GET"),
            ("20260101094300", {"User-Agent": CHROME_UA}, "HEAD"),
        ]
        for name, headers, method in cases:
            with self.subTest(headers=headers, method=method):
                resp = await self._get(
                    f"/api/eufy_sdk/recording/entry_a/{CAM}/0/{name}.mp4",
                    headers,
                    method=method,
                )
                self.assertIn(resp.status, (200, 206))
                self.assertNotIn(
                    "X-Eufy-Progressive", self.bridge.recording_headers[-1]
                )
        self.assertEqual(
            self.bridge.requests[0], f"/recording/{CAM}/20260101094100.mp4?cipher=0"
        )

    async def test_empty_stream_fails_and_is_not_cached(self) -> None:
        self.bridge.progressive_supported = True
        self.bridge.progressive_body = b""
        url = await self._live_url("20260101095500")
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(resp.status, 502)
        self.bridge.progressive_body = FRAGMENTED
        retry = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(await retry.read(), FRAGMENTED)
        self.assertEqual(len(self.bridge.requests), 2)

    async def test_old_bridge_with_content_length_answers_whole_mp4(self) -> None:
        self.bridge.progressive_supported = False
        name = "20260101093200"
        url = await self._live_url(name)
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.content_length, len(MP4))
        self.assertEqual(await resp.read(), MP4)
        self.assertEqual(
            self.bridge.recording_headers[-1].get("X-Eufy-Progressive"), "1"
        )
        again = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(await again.read(), MP4)
        self.assertEqual(len(self.bridge.requests), 1)

    async def test_range_during_streaming_waits_for_same_bytes(self) -> None:
        self.bridge.progressive_supported = True
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        name = "20260101093300"
        url = await self._live_url(name)
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        first = await asyncio.wait_for(
            resp.content.readexactly(min(24, len(FRAGMENTED))), 2
        )
        range_task = asyncio.ensure_future(
            self._get(
                f"/api/eufy_sdk/recording/entry_a/{CAM}/0/{name}.mp4",
                {"User-Agent": CHROME_UA, "Range": "bytes=2-17"},
            )
        )
        await asyncio.sleep(0)
        self.assertFalse(range_task.done())
        gate.set()
        self.assertEqual(first + await asyncio.wait_for(resp.read(), 2), FRAGMENTED)
        ranged = await asyncio.wait_for(range_task, 2)
        self.assertEqual(ranged.status, 206)
        self.assertEqual(ranged.body, FRAGMENTED[2:18])
        self.assertEqual(
            ranged.headers["Content-Range"], f"bytes 2-17/{len(FRAGMENTED)}"
        )
        self.assertEqual(len(self.bridge.requests), 1)

    async def test_disconnected_stream_still_completes_the_cache(self) -> None:
        self.bridge.progressive_supported = True
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        name = "20260101093400"
        key = f"entry_a/{CAM}/0/{name}"
        url = await self._live_url(name)
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        await asyncio.wait_for(resp.content.readexactly(min(24, len(FRAGMENTED))), 2)
        resp.close()
        gate.set()
        async with asyncio.timeout(2):
            while key not in self.view._kept:  # noqa: SLF001, ASYNC110
                await asyncio.sleep(0.01)
        again = await self._get(
            f"/api/eufy_sdk/recording/entry_a/{CAM}/0/{name}.mp4",
            {"User-Agent": CHROME_UA},
        )
        self.assertEqual((again.status, again.body), (200, FRAGMENTED))
        self.assertEqual(len(self.bridge.requests), 1)

    async def test_bridge_failure_midstream_does_not_cache_partial_mp4(self) -> None:
        self.bridge.progressive_supported = True
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        name = "20260101093500"
        key = f"entry_a/{CAM}/0/{name}"
        url = await self._live_url(name)
        resp = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        await asyncio.wait_for(resp.content.readexactly(min(24, len(FRAGMENTED))), 2)
        self.bridge.fail_stream = True
        gate.set()
        with self.assertRaises((aiohttp.ClientError, ConnectionError)):
            await asyncio.wait_for(resp.read(), 2)
        async with asyncio.timeout(2):
            while key in self.view._kept or key in self.view._pending:  # noqa: SLF001, ASYNC110
                await asyncio.sleep(0.01)
        self.bridge.fail_stream = False
        del self.bridge.mid_gates[CAM]
        again = await self.session.get(url, headers={"User-Agent": CHROME_UA})
        self.assertEqual(again.status, 200)
        self.assertEqual(await asyncio.wait_for(again.read(), 2), FRAGMENTED)
        self.assertEqual(len(self.bridge.requests), 2)

    async def test_view_maps_bridge_failures(self) -> None:
        path = f"/api/eufy_sdk/recording/entry_a/{CAM}/0/20260101003000.mp4"
        for bridge_status, status in ((404, 404), (502, 502), (400, 502)):
            self.bridge.mp4_status = bridge_status
            with self.subTest(bridge_status=bridge_status):
                self.assertEqual((await self._get(path)).status, status)
        with self.assertLogs(media_source._LOGGER, "WARNING"):  # noqa: SLF001
            await self._get(path)
        self.entry.data["port"] = _closed_port()
        self.assertEqual((await self._get(path)).status, 502)

    async def test_view_refuses_what_isnt_a_loaded_camera_recording(self) -> None:
        for path in (
            f"/api/eufy_sdk/recording/entry_a/{CAM}/0/2026.mp4",
            f"/api/eufy_sdk/recording/entry_a/{SENSOR}/0/20260101003000.mp4",
            f"/api/eufy_sdk/recording/gone/{CAM}/0/20260101003000.mp4",
        ):
            with self.subTest(path=path):
                self.assertIn((await self._get(path)).status, (400, 404))
        self.assertEqual(self.bridge.requests, [])

    async def _resolve(
        self,
        agent: str = IOS_UA,
        name: str = "h264_20260101003000",
        target: str | None = None,
    ) -> media_source.PlayMedia:
        request = make_mocked_request(
            "GET", "/api/websocket", headers={"User-Agent": agent}
        )
        item = MediaSourceItem(self.hass, DOMAIN, f"entry_a/{CAM}/3/{name}", target)
        token = media_source.current_request.set(request)
        try:
            return await self.source.async_resolve_media(item)
        finally:
            media_source.current_request.reset(token)

    async def test_only_local_ios_h264_uses_hls(self) -> None:
        for agent, name, target in (
            (CHROME_UA, "h264_20260101003000", None),
            (SAFARI_UA, "h264_20260101003000", None),
            (IOS_UA, "h265_20260101003000", None),
            (IOS_UA, "20260101003000", None),
            (IOS_UA, "h264_20260101003000", "media_player.tv"),
        ):
            with self.subTest(agent=agent, name=name, target=target):
                self.assertEqual(
                    (await self._resolve(agent, name, target)).mime_type, "video/mp4"
                )
        self.assertEqual(self.bridge.requests, [])

    async def test_ios_old_bridge_shares_regular_mp4(self) -> None:
        play = await self._resolve()
        self.assertEqual(play.mime_type, "video/mp4")
        self.assertEqual(
            (await self._get(play.url, {"Range": "bytes=0-1"})).body, MP4[:2]
        )
        self.assertEqual(len(self.bridge.requests), 1)
        self.assertEqual(self.view.events, {})

    async def test_ios_remux_error_falls_back_to_mp4(self) -> None:
        self.bridge.progressive_supported = True
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        with patch(
            "custom_components.eufy_sdk.recording_hls._remux", side_effect=ValueError
        ):
            try:
                play = await asyncio.wait_for(self._resolve(), 3)
            finally:
                gate.set()
        self.assertEqual(play.mime_type, "video/mp4")
        self.assertEqual(
            (await self._get(play.url, {"User-Agent": IOS_UA})).body, FRAGMENTED
        )
        self.assertEqual(len(self.bridge.requests), 1)
        self.assertEqual(self.view.events, {})

    async def _early_hls(self) -> str:
        self.bridge.progressive_supported = True
        self.bridge.progressive_body = await asyncio.to_thread(_test_clip)
        self.bridge.cut = len(self.bridge.progressive_body) * 2 // 3
        gate = self.bridge.mid_gates[CAM] = asyncio.Event()
        self.addCleanup(gate.set)
        async with asyncio.timeout(5):
            first, second = await asyncio.gather(
                self._resolve(), self._resolve(SAFARI_UA + " Mobile/15E148")
            )
        self.assertEqual(first.mime_type, "application/x-mpegURL")
        self.assertEqual(first.url, second.url)
        self.assertEqual(len(self.bridge.requests), 1)
        self.assertEqual(self.bridge.recording_headers[0]["X-Eufy-Progressive"], "1")
        self.assertNotIn(CAM, first.url)
        return first.url.split("/")[-2]

    async def _hls(
        self, session: str, asset: str, headers: dict | None = None
    ) -> web.Response:
        view = self.hass.http.register_view.call_args_list[1].args[0]
        self.assertTrue(view.requires_auth)
        request = make_mocked_request(
            "GET", view.url.format(session=session, asset=asset), headers=headers or {}
        )
        with patch.object(
            media_source,
            "async_sign_path",
            side_effect=lambda _, path, _ttl: path + "?authSig=test",
        ):
            return await view.get(request, session, asset)

    async def test_ios_hls_signed_and_playable_before_download_finishes(self) -> None:
        session = await self._early_hls()
        event = next(iter(self.view.events.values()))
        try:
            playlist = await self._hls(session, "index.m3u8")
            self.assertEqual(playlist.headers["Cache-Control"], "private, no-store")
            self.assertIn("#EXT-X-PLAYLIST-TYPE:EVENT", playlist.text)
            self.assertIn("#EXT-X-START:TIME-OFFSET=0", playlist.text)
            self.assertNotIn("#EXT-X-ENDLIST", playlist.text)
            self.assertIn(f'/{session}/init.mp4?authSig=test"', playlist.text)
            self.assertIn(f"/{session}/s0.m4s?authSig=test", playlist.text)
            init = await self._hls(session, "init.mp4")
            segment = await self._hls(session, "s0.m4s")
            with av.open(io.BytesIO(init.body + segment.body)) as src:
                self.assertEqual(len(list(src.decode(video=0))), 10)
            partial = await self._hls(session, "s0.m4s", {"Range": "bytes=0-1"})
            self.assertEqual(partial.status, 206)
            self.assertEqual(partial.body, segment.body[:2])
            self.assertEqual((await self._hls(session, "s999.m4s")).status, 404)
            self.assertEqual((await self._hls("invalid", "init.mp4")).status, 404)
        finally:
            self.bridge.mid_gates[CAM].set()
            async with asyncio.timeout(3):
                while not event.finished:  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
        self.assertIn("#EXT-X-ENDLIST", (await self._hls(session, "index.m3u8")).text)
        self.assertEqual((await self._resolve()).mime_type, "video/mp4")
        self.assertEqual(len(self.bridge.requests), 1)
        self.entry.state = ConfigEntryState.NOT_LOADED
        self.assertEqual((await self._hls(session, "init.mp4")).status, 404)
        self.view._expire(next(iter(self.view.events)), session)  # noqa: SLF001
        self.assertEqual(self.view.events, {})

    async def test_ios_failed_transfer_invalidates_partial_event(self) -> None:
        self.bridge.fail_stream = True
        session = await self._early_hls()
        self.bridge.mid_gates[CAM].set()
        async with asyncio.timeout(3):
            while self.view.events:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        self.assertEqual((await self._hls(session, "index.m3u8")).status, 404)
        self.bridge.progressive_supported = False
        self.assertEqual((await self._resolve()).mime_type, "video/mp4")
        self.assertEqual(len(self.bridge.requests), 2)
