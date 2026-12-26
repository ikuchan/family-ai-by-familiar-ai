"""端末のアプリの自動更新（端-c・2026-12-26 本人「すべてのアプリに自動更新の仕組みを入れる」・課題9 §8.14）。

機体は、端末の口の隣で、新しいアプリの版の知らせ（`version.json`）と APK（`paju.apk`）だけを渡す。受ける相手の確かめ
（番地・Origin・端末の名前・合言葉）は、話すつなぎと同じ。
"""

from __future__ import annotations

import asyncio

import aiohttp
import pytest

from familiar_agent.io.device_link import DeviceLink

KEY = "k" * 16
AUTH = {"Authorization": f"Bearer {KEY}"}


async def _push(*_a) -> None:
    return None


def _get(tmp_path, path, headers=AUTH):
    async def go():
        link = DeviceLink(
            _push, {}, host="127.0.0.1", port=0, keys=f"tab:{KEY}", app_dir=str(tmp_path)
        )
        assert await link.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"http://127.0.0.1:{link.port}{path}", headers=headers
                ) as resp:
                    return resp.status, await resp.read()
        finally:
            await link.close()

    return asyncio.run(asyncio.wait_for(go(), 5.0))


@pytest.fixture
def shelf(tmp_path):
    (tmp_path / "version.json").write_bytes(b'{"code":2}')
    (tmp_path / "paju.apk").write_bytes(b"apk")
    (tmp_path / "other.txt").write_bytes(b"x")
    return tmp_path


def test_a_device_with_its_key_gets_the_version_and_the_apk(shelf):
    assert _get(shelf, "/app/version.json?name=tab") == (200, b'{"code":2}')
    assert _get(shelf, "/app/paju.apk?name=tab") == (200, b"apk")


@pytest.mark.parametrize(
    ("path", "headers", "status"),
    [
        ("/app/paju.apk?name=tab", {}, 401),
        ("/app/paju.apk", AUTH, 400),
        ("/app/paju.apk?name=tab", {**AUTH, "Origin": "http://x"}, 403),
        ("/app/other.txt?name=tab", AUTH, 404),  # 置き場のほかの物は渡さない
        ("/app/..%2Fother.txt?name=tab", AUTH, 404),
    ],
)
def test_the_shelf_is_guarded_like_the_link(shelf, path, headers, status):
    assert _get(shelf, path, headers)[0] == status


def test_nothing_published_yet_is_not_found(tmp_path):
    assert _get(tmp_path, "/app/version.json?name=tab")[0] == 404
