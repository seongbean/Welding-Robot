"""용접기 신호 (numpy 없음). 시뮬레이션과 시연 환경에는 실제 용접기가 없어서 점화 확인과 아크 OFF 확인을 타이머로 만든다.

실기 용접기를 붙일 때는 같은 인터페이스(step(dt, arc_cmd, crater_cmd) → 전류 감지 bool)로 용접기 I/O를 감싼다.
"""
from __future__ import annotations

import os

import yaml

from .state_machine import CONFIG_PATH


class VirtualWelder:
    """아크 명령이 ignite_delay_s 이어지면 전류 감지, 명령이 꺼지고 off_delay_s 뒤 전류 사라짐.

    fail_ignition: 참이면 점화하지 않는다 (점화 실패 시험). drop(t): t초 동안 전류를 끊는다 (아크 끊김 시험)."""

    def __init__(self, ignite_delay_s: float = 0.2, off_delay_s: float = 0.1, fail_ignition: bool = False):
        self.ignite_delay, self.off_delay = float(ignite_delay_s), float(off_delay_s)
        self.fail_ignition = bool(fail_ignition)
        self.current = False
        self.crater = False
        self._t_on = self._t_off = 0.0
        self._drop = 0.0

    @classmethod
    def from_config(cls, path: str | None = None, **kw) -> 'VirtualWelder':
        vals = {}
        p = path or CONFIG_PATH
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                vals = (yaml.safe_load(f) or {}).get('welder', {})
        vals.update(kw)
        return cls(**vals)

    def drop(self, seconds: float) -> None:
        self._drop = max(self._drop, float(seconds))
        self.current = False

    def step(self, dt: float, arc_cmd: bool, crater_cmd: bool = False) -> bool:
        self.crater = bool(arc_cmd and crater_cmd)
        if self._drop > 0:
            self._drop -= dt
            self._t_on = 0.0
            self.current = False
            return self.current
        if arc_cmd:
            self._t_off = 0.0
            self._t_on += dt
            if not self.fail_ignition and self._t_on >= self.ignite_delay - 1e-9:
                self.current = True
        else:
            self._t_on = 0.0
            if self.current:
                self._t_off += dt
                if self._t_off >= self.off_delay - 1e-9:
                    self.current = False
        return self.current

    def config(self) -> dict:
        return {'kind': 'virtual', 'ignite_delay_s': self.ignite_delay, 'off_delay_s': self.off_delay,
                'fail_ignition': self.fail_ignition}
