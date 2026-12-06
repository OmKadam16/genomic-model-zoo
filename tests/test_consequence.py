import pytest

from zoo.data.consequence import classify

G = "NM_001165963.4(SCN1A):"


@pytest.mark.parametrize("name,expected", [
    (G + "c.5734C>T (p.Arg1912Ter)", "nonsense"),
    (G + "c.4547C>A (p.Ser1516Tyr)", "missense"),
    (G + "c.3255A>G (p.Lys1085=)", "synonymous"),
    (G + "c.1A>G (p.Met1Val)", "start_lost"),
    (G + "c.1A>G (p.Met1?)", "start_lost"),
    (G + "c.964+2T>C", "splice"),
    (G + "c.965-8A>G", "splice"),
    (G + "c.964+35G>A", "intronic"),
    (G + "c.-25C>T", "utr"),
    (G + "c.*120G>A", "utr"),
    (G + "c.6030A>G (p.Ter2010Trp)", "other"),
    ("weird", "other"),
    (None, "other"),
])
def test_classify(name, expected):
    assert classify(name) == expected
