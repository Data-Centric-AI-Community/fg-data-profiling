import pandas as pd
import pytest

from data_profiling.model.pandas.describe_categorical_pandas import (
    length_summary_vc,
    word_summary_vc,
)

value_counts_w_words = pd.Series(index=["The dog", "is hungry"], data=[2, 1])


@pytest.mark.parametrize(
    "values",
    [
        # odd count, no length holds half of the values
        ["a", "b", "c", "dd", "eee", "ffff", "gggg"],
        # even count, median falls between two lengths
        ["a", "b", "cc", "ddd", "eeee", "ffff"],
        # one length holds more than half of the values
        ["a", "b", "c", "dddd"],
    ],
)
def test_length_summary_vc_median_length(values):
    series = pd.Series(values)
    summary = length_summary_vc(series.value_counts())
    assert summary["median_length"] == series.str.len().median()


def test_word_summary_vc():
    assert (
        word_summary_vc(vc=value_counts_w_words)["word_counts"].to_dict()
        == pd.Series(index=["the", "dog", "is", "hungry"], data=[2, 2, 1, 1]).to_dict()
    )


@pytest.mark.parametrize("stop_words", [["The"], ["the", "a"]])
def test_word_summary_vc_with_stop_words(stop_words):
    assert (
        word_summary_vc(vc=value_counts_w_words, stop_words=stop_words)[
            "word_counts"
        ].to_dict()
        == pd.Series(index=["dog", "is", "hungry"], data=[2, 1, 1]).to_dict()
    )
