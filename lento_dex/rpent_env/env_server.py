"""RPent env server for the Allegro hand (drop-in for components/sim/libero/env_server.py).

Runs inside RPent's Python env (it imports rpent.*) and serves
AllegroLiberoEnv over the same HTTP RPC methods LIBERO's server exposes, plus
env.set_grasp and env.success_report. Started by the `allegro` robot plugin,
or by hand and passed to rpent via --env-endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rpent.components.env.facade import BaseEnvFacade  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402

from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv  # noqa: E402


class AllegroEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """Every call runs on the main thread: one MuJoCo GL context."""

    def __init__(self, env: AllegroLiberoEnv, *, meta: dict):
        self._env = env
        self._meta = dict(meta)
        super().__init__()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update({
            "env.raw_obs": self.raw_obs,
            "env.check_success": self.check_success,
            "env.get_pad_contacts": self.get_pad_contacts,
            "env.set_grasp": self.set_grasp,
            "env.success_report": self.success_report,
        })
        self._readonly_methods = {"env.get_env_meta"}

    def get_env_meta(self) -> dict:
        return dict(self._meta)

    def get_action_spec(self) -> dict:
        return self._env.get_action_spec()

    def reset(self):
        return self._env.reset()

    def step(self, action):
        return self._env.step(action)

    def chunk_step(self, actions, *, return_all_frames: bool = False):
        frames, rews, terms, truncs, info = [], [], [], [], {}
        for a in actions:
            obs, rew, term, trunc, info = self._env.step(a)
            frames.append(obs)
            rews.append(rew)
            terms.append(term)
            truncs.append(trunc)
            if term or trunc:
                break
        return (frames if return_all_frames else frames[-1], rews, terms, truncs, info)

    def raw_obs(self) -> dict:
        return self._env.raw_obs()

    def render_camera(self, camera_name: str = "agentview", height: int = 1024, width: int = 1024,
                      depth: bool = False):
        return self._env.render_camera(camera_name, height, width, depth)

    def get_camera_meta(self, camera_name: str = "agentview", height: int = 256, width: int = 256):
        return self._env.get_camera_meta(camera_name, height, width)

    def get_task_language(self) -> str:
        return self._env.get_task_language()

    def check_success(self) -> bool:
        return self._env.check_success()

    def get_pad_contacts(self) -> dict:
        return self._env.get_pad_contacts()

    def set_grasp(self, mode: str, aperture: float = 0.0, force: str = "medium") -> dict:
        return self._env.set_grasp(mode, aperture, force)

    def success_report(self) -> dict:
        return self._env.success_report()

    def close(self) -> None:
        self._env.close()


class TeacherModelServer:
    """OpenAI-style chat endpoint that answers every planner request with the teacher's next cell.

    RPent builds Lento's full request (system prompt, history, images) and sends
    it here instead of to Lento; the reply is the same single `python(code=...)`
    tool call Lento would produce. --record-trajectory then stores request and
    reply exactly as for a real Lento episode.
    """

    def __init__(self, env: AllegroLiberoEnv, host: str, port: int, log_path: str | None,
                 dagger: dict | None = None):
        self.env, self.lock, self.n = env, threading.Lock(), 0
        self.log_path = log_path
        # DAgger: {"url", "model", "model_turns", "max_turns"}. The model at `url` drives for the
        # first model_turns decisions, then the teacher takes over; every decision is logged
        # with the teacher's label for that exact state.
        self.dagger = dagger
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    body = {"object": "list", "data": [{"id": "lento-teacher", "object": "model"}]}
                    return self._send(200, json.dumps(body).encode())
                return self._send(200, b'{"status": "ok"}')

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    return self._send(404, b'{"error": "not found"}')
                try:
                    reply = server.reply(req)
                except Exception as exc:  # surface teacher bugs to RPent's log
                    return self._send(500, json.dumps({"error": {"message": repr(exc)}}).encode())
                if req.get("stream"):
                    return self._send(200, server.as_stream(reply), "text/event-stream")
                return self._send(200, json.dumps(reply).encode())

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def reply(self, req: dict) -> dict:
        if self.dagger:
            return self.dagger_reply(req)
        with self.lock:  # RPent waits for the planner, so the sim is idle here
            cell = self.env.teacher.next_cell()
            self.n += 1
            n = self.n
            info = {"n": n, "phase": self.env.teacher.phase, "perturbation": self.env.perturbation,
                    **self.env.teacher.summary(), "success": self.env.check_success(),
                    "checks": self.env.success_report(),
                    "obj": [round(float(v), 4) for v in self.env.teacher._obj_pos()],
                    "tcp": [round(float(v), 4) for v in self.env.eef_pose()[0]], "cell": cell}
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(info) + "\n")
        args = json.dumps({"code": cell})
        return {
            "id": f"chatcmpl-teacher-{n}", "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "lento-teacher"),
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"call_teacher_{n}", "type": "function",
                                "function": {"name": "python", "arguments": args}}]}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def _tool_reply(self, cell: str, n: int, model: str) -> dict:
        return {
            "id": f"chatcmpl-teacher-{n}", "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"call_teacher_{n}", "type": "function",
                                "function": {"name": "python", "arguments": json.dumps({"code": cell})}}]}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def dagger_reply(self, req: dict) -> dict:
        import urllib.request
        cfg, env, t = self.dagger, self.env, self.env.teacher
        with self.lock:  # the sim is idle while RPent waits for the planner
            self.n += 1
            n = self.n
            label, situation = t.relabel()
            info = {"n": n, "situation": situation, "diag": getattr(t, "last_diag", None),
                    "label": label, "success": env.check_success(),
                    "checks": env.success_report(),
                    "obj": [round(float(v), 4) for v in t._obj_pos()],
                    "tcp": [round(float(v), 4) for v in env.eef_pose()[0]]}
        if n <= cfg["model_turns"] and situation != "toppled":
            body = dict(req, model=cfg["model"], stream=False)
            body.pop("stream_options", None)
            r = urllib.request.Request(cfg["url"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=600) as resp:
                reply = json.loads(resp.read())
            try:
                code = json.loads(reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["code"]
            except (KeyError, IndexError, TypeError, ValueError):
                code = None
            info.update(driver="model", executed=code)
            reply["model"] = req.get("model", reply.get("model"))
        else:
            if label is None or n > cfg["max_turns"]:
                label_exec = t._finish_cell(False)
                with self.lock:
                    env.give_up()
            else:
                label_exec = label
            info.update(driver="teacher", executed=label_exec)
            reply = self._tool_reply(label_exec, n, req.get("model", "lento-teacher"))
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(info) + "\n")
        return reply

    @staticmethod
    def as_stream(reply: dict) -> bytes:
        base = {k: reply[k] for k in ("id", "created", "model")}
        call = reply["choices"][0]["message"]["tool_calls"][0]
        chunks = [
            {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "finish_reason": None, "delta": {
                "role": "assistant", "tool_calls": [{"index": 0, **call}]}}]},
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {}}]},
            {**base, "object": "chat.completion.chunk", "choices": [], "usage": reply["usage"]},
        ]
        return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--transport", choices=["socket", "http"], default="http")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--suite", default="allegro_grasp")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-episode-steps", type=int, default=10000)
    p.add_argument("--reset-protocol-id", default=None,
                   help="echoed in env meta; must match what the RPent client expects")
    p.add_argument("--parent-watch", action="store_true")
    p.add_argument("--teacher-port", type=int, default=0,
                   help="also serve the scripted teacher as an OpenAI-style planner on this port")
    p.add_argument("--perturb", default="auto", help="teacher perturbation: auto|none|shift|wrong_mode|underforce")
    p.add_argument("--teacher-log", default=None, help="append one JSON line per teacher decision")
    p.add_argument("--dagger-url", default=None, help="DAgger: planner the model requests are forwarded to")
    p.add_argument("--dagger-model", default=None, help="DAgger: model name at --dagger-url")
    p.add_argument("--dagger-model-turns", type=int, default=10)
    p.add_argument("--dagger-max-turns", type=int, default=24)
    args = p.parse_args()

    teacher = args.teacher_port > 0
    env = AllegroLiberoEnv(args.suite, args.task, args.seed, args.max_episode_steps, teacher=teacher,
                           perturb=None if args.perturb == "none" else args.perturb)
    if teacher:
        dagger = None
        if args.dagger_url:
            dagger = {"url": args.dagger_url, "model": args.dagger_model,
                      "model_turns": args.dagger_model_turns, "max_turns": args.dagger_max_turns}
        TeacherModelServer(env, args.host, args.teacher_port, args.teacher_log, dagger=dagger)
    meta = {"suite": args.suite, "task": args.task, "seed": args.seed,
            "max_episode_steps": args.max_episode_steps}
    if args.reset_protocol_id:
        meta["reset_protocol"] = args.reset_protocol_id
    facade = AllegroEnvFacade(env, meta=meta)
    try:
        facade.serve(transport=args.transport, host=args.host, port=args.port,
                     parent_watch=args.parent_watch)
    finally:
        facade.close()


if __name__ == "__main__":
    main()
