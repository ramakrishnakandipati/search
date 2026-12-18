from src.tokenizer import extract_codes, is_sku_like, matched_tokens, tokenize


def test_hyphenated_and_stripped_both_indexed():
    toks = tokenize("PRT-4092-B")
    assert "prt-4092-b" in toks and "prt4092b" in toks
    assert "4092" in toks


def test_hyphen_and_stripped_queries_match_each_other():
    assert set(tokenize("XJ900REV2")) & set(tokenize("XJ900-REV2"))
    assert "xj900rev2" in tokenize("XJ900-REV2")


def test_plain_words_and_stopwords():
    assert tokenize("The trail shoes for mud") == ["trail", "shoes", "mud"]


def test_empty_and_punctuation():
    assert tokenize("") == [] and tokenize(None) == [] and tokenize("!!! ---") == []


def test_sku_detection():
    assert is_sku_like("PRT-4092-B") and is_sku_like("xj900rev2") and is_sku_like("7A-3342/C")
    assert not is_sku_like("footwear for muddy trails")
    assert not is_sku_like("usb-c cable") and not is_sku_like("4k tv")


def test_extract_codes_normalises_separators():
    assert extract_codes("find 7A-3342/C please") == ["7a-3342-c"]


def test_matched_tokens():
    assert "prt-4092-b" in matched_tokens("PRT-4092-B", "Seal kit PRT-4092-B")
    assert matched_tokens("zzz", "nothing here") == []
