import dataclasses

from longctx.common import supported_config_kwargs


@dataclasses.dataclass
class V5Args:
    warmup_steps: float = 0


@dataclasses.dataclass
class V4Args:
    warmup_ratio: float = 0.0
    warmup_steps: int = 0


def test_warmup_ratio_becomes_fractional_warmup_steps_when_removed():
    assert supported_config_kwargs(V5Args, {"warmup_ratio": 0.03}) == {"warmup_steps": 0.03}


def test_warmup_ratio_kept_when_accepted():
    assert supported_config_kwargs(V4Args, {"warmup_ratio": 0.03}) == {"warmup_ratio": 0.03}
