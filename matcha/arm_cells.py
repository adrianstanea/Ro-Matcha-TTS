"""Arm combinations that no signed brief has a cell for, refused at config time (``matcha.engine_config``) and at model
build (``matcha.models.matcha_tts.MatchaTTS``) with these messages, so both name the missing cell the same way.

SPK (research/35 §7; docs/collab/contract/SPK-brief.md §2 lists the cells, §3.5 and §5 state that there is no SPK x D1
and no SPK x M1 cell) was cut from fa95827 beside D1 and M1, and the integrator's ruling for the merged fork is that a
combination without a cell fails at config time. D1 x M1 is refused by research/35 §5 ruling 2 (its message is in
``MatchaTTS.__init__``)."""

NO_SPK_D1_CELL = "no SPK×D1 cell in research/35 §7 / SPK brief §2 (separate arms; brief §3.5)"
NO_SPK_M1_CELL = "no SPK×M1 cell in research/35 §7 / SPK brief §2 (separate arms; brief §3.5)"
