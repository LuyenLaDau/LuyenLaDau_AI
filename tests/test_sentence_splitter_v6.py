import pytest
from app.domains.interview.sentence_splitter import StreamSentenceSplitter

def test_first_chunk_respects_configured_maximum_without_losing_remainder():
    splitter=StreamSentenceSplitter(2,4)
    first=splitter.add_token('một hai ba bốn năm sáu ')
    assert first=='một hai ba bốn.'
    assert splitter.flush()=='năm sáu.'

def test_partial_word_is_not_split_when_tokens_arrive_in_the_middle():
    splitter=StreamSentenceSplitter(2,3)
    assert splitter.add_token('một hai b') is None
    assert splitter.add_token('a ')=='một hai ba.'

def test_decimal_is_not_a_first_chunk_punctuation_boundary():
    splitter=StreamSentenceSplitter(2,10)
    assert splitter.add_token('giá trị 3.14 vẫn đúng ') is None

def test_invalid_bounds_are_rejected():
    with pytest.raises(ValueError): StreamSentenceSplitter(5,2)
