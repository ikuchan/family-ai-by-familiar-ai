"""見た印は、その `see`・`look` が撮った写真を持つ（出-es 第 6 段・2026-12-11）。

調べものは並んで走るので、2 つの見るが重なりうる。撮ってから写真の場所を読むまでに待ち（いま向いている
定点の名前を引く）があると、そのあいだに次の撮影が場所を書き換え、前の印が次の写真を持っていた。
"""

from __future__ import annotations

import asyncio

from familiar_agent.loop.event_loop import InformationProcessing

from tests.test_event_loop import _agent


class _Camera:
    """撮るたびに新しい場所へ保存する（本物の `CameraTool.capture` と同じく `last_capture_path` を書き換える）。"""

    def __init__(self) -> None:
        self.last_capture_path: str | None = None
        self.shots = 0

    async def call(self, action, _tool_input):
        self.shots += 1
        self.last_capture_path = f"/tmp/captures/capture_{self.shots}.jpg"
        return f"撮った {self.shots}", "BASE64"

    async def position(self):
        return None


class _Detector:
    async def labels(self, _path):
        return ["chair"]


def _image_paths(agent) -> list:
    return [
        c.kwargs.get("image_path")
        for c in agent._memory.save_async_with_id.call_args_list
        if c.kwargs.get("direction") == "観察"
    ]


async def _never(*_a, **_kw):
    await asyncio.sleep(3600)


def test_two_overlapping_looks_each_keep_their_own_picture(monkeypatch) -> None:
    import familiar_agent.loop.event_loop as mod

    async def scenario():
        a = _agent(stream_returns=[])
        camera = _Camera()
        a._camera = camera
        a._person_detector = _Detector()
        ip = InformationProcessing(a)
        ip._req.request_text = "周りを見て"
        monkeypatch.setattr(mod, "extract_entities", _never)
        gate = asyncio.Event()

        async def _pose():
            await gate.wait()
            return ""

        monkeypatch.setattr(ip, "_current_pose_name", _pose)
        first = asyncio.create_task(ip._run_camera("see", {}))
        while camera.shots < 1:
            await asyncio.sleep(0)
        second = asyncio.create_task(ip._run_camera("see", {}))
        while camera.shots < 2:
            await asyncio.sleep(0)
        gate.set()
        await asyncio.wait_for(asyncio.gather(first, second), 5)
        paths = _image_paths(a)
        await ip.close()
        return paths

    paths = asyncio.run(scenario())
    assert sorted(paths) == ["/tmp/captures/capture_1.jpg", "/tmp/captures/capture_2.jpg"], paths
