"""용접 단계 전이 모듈 시험용 고장 주입 (numpy 없음). 운동학 사이클 실행기와 Isaac 실행기의 --inject로 쓴다.

지정 하나 = '<종류>@<진행도 s>[:<값>]'. 용접 단계에서 진행도가 처음 s에 닿은 주기에 한 번 일어난다.
- seam_lost@S[:초]   손목 단면을 그 시간 동안 못 잼 (기본 1.0 s)
- track@S[:mm]       추종 오차를 0.5 s 동안 그만큼 더함 (기본 5 mm)
- ik_fail@S          역기구학 실패 한 주기
- arc_lost@S[:초]    용접기 전류가 그 시간 동안 끊김 (기본 0.5 s)
- estop@S            비상정지 (0.2 s 동안 눌림)
- stop@S             작업 중지 버튼 한 번 (일시정지)
- abort@S            작업 중지 두 번 (일시정지 0.5 s 뒤 한 번 더 → 후퇴, 결과 aborted)
- ignition_fail      진행도 없이: 가상 용접기가 점화하지 않음
"""
from __future__ import annotations

from dataclasses import dataclass, field

KINDS = {'seam_lost': 1.0, 'track': 5.0, 'ik_fail': 0.0, 'arc_lost': 0.5, 'estop': 0.2, 'stop': 0.0, 'abort': 0.5}


@dataclass
class Fault:
    kind: str
    s: float
    value: float
    fired: bool = False
    t0: float = 0.0
    second: bool = False      # abort의 두 번째 중지를 눌렀음


def parse(spec: str) -> Fault | str:
    spec = spec.strip()
    if spec == 'ignition_fail':
        return spec
    if '@' not in spec:
        raise ValueError(f'고장 지정은 종류@진행도[:값] (예: seam_lost@0.5:1.0): {spec!r}')
    kind, rest = spec.split('@', 1)
    if kind not in KINDS:
        raise ValueError(f'알 수 없는 고장 {kind!r}, 가능한 값: {", ".join(KINDS)}, ignition_fail')
    s, _, v = rest.partition(':')
    return Fault(kind, float(s), float(v) if v else KINDS[kind])


@dataclass
class FaultPlan:
    faults: list = field(default_factory=list)
    ignition_fail: bool = False
    # 이번 주기 출력
    section_ok: bool = True
    track_add_mm: float = 0.0
    ik_ok: bool = True
    estop: bool = False
    stop: bool = False
    arc_drop_s: float = 0.0

    @classmethod
    def from_specs(cls, specs) -> 'FaultPlan':
        plan = cls()
        for sp in specs or []:
            for one in str(sp).split(','):
                if not one.strip():
                    continue
                f = parse(one)
                if f == 'ignition_fail':
                    plan.ignition_fail = True
                else:
                    plan.faults.append(f)
        return plan

    def update(self, t: float, phase: str, s: float) -> None:
        """주기 시작에 부른다. 이번 주기에 걸린 고장을 출력 필드에 둔다."""
        self.section_ok, self.track_add_mm, self.ik_ok = True, 0.0, True
        self.estop = self.stop = False
        self.arc_drop_s = 0.0
        for f in self.faults:
            if not f.fired and phase == 'weld' and s >= f.s:
                f.fired, f.t0 = True, t
                if f.kind in ('ik_fail', 'stop', 'abort'):
                    self.ik_ok = self.ik_ok and f.kind != 'ik_fail'
                    self.stop = self.stop or f.kind in ('stop', 'abort')
                if f.kind == 'arc_lost':
                    self.arc_drop_s = f.value
            if not f.fired:
                continue
            age = t - f.t0
            if f.kind == 'seam_lost' and age < f.value:
                self.section_ok = False
            elif f.kind == 'track' and age < 0.5:
                self.track_add_mm += f.value
            elif f.kind == 'estop' and age < f.value:
                self.estop = True
            elif f.kind == 'abort' and f.value <= age and not f.second:
                f.second = True
                self.stop = True

    def describe(self) -> list[str]:
        out = [f'{f.kind}@{f.s:g}:{f.value:g}' for f in self.faults]
        return out + (['ignition_fail'] if self.ignition_fail else [])
