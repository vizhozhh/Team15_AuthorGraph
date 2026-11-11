import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
kw = importlib.import_module("09b_author_keywords")


def page(body):
    return f"<html><body><article>{body}</article></body></html>"


def test_marked_section_is_split_and_normalised():
    html = page('<div class="ltx_keywords">Keywords: Graph Neural Networks (GNN); Time Series, Recommender Systems.</div>')
    assert kw.keywords_of_page(html) == (["graph neural network", "time series", "recommender system"], "marked")


def test_index_terms_are_read_too():
    html = page('<div class="ltx_keywords">Index Terms: data slicing, model validation</div>')
    assert kw.keywords_of_page(html)[0] == ["data slicing", "model validation"]


def test_list_whose_separators_were_lost_splits_at_capitals():
    terms = kw.terms_of("Global optimization Bayesian optimization Acquisition function optimization")
    assert terms == ["global optimization", "bayesian optimization", "acquisition function optimization"]


def test_keyword_line_in_text_stops_at_the_next_section():
    html = page("<p>We study this. Keywords: Code completion, neural networks, naturalness of software 1 Introduction In software</p>")
    assert kw.keywords_of_page(html) == (["code completion", "neural network", "naturalness of software"], "text")


def test_the_word_keywords_in_prose_is_not_a_list():
    html = page("<p>The query uses keywords such as OPTIONAL, FILTER, and UNION [9]. Note that these nodes are variables.</p>")
    assert kw.keywords_of_page(html) == ([], None)


def test_page_without_keywords_gives_nothing():
    assert kw.keywords_of_page(page("<p>Only an abstract.</p>")) == ([], None)


def test_singular_keeps_words_that_end_in_s():
    assert kw.normalise("Big Data Analytics") == "big data analytics"
    assert kw.normalise("Time Series") == "time series"
    assert kw.normalise("Queries") == "query"
    assert kw.normalise("Language Models") == "language model"
    assert kw.normalise("Text Embeddings") == "text embedding"
    assert kw.normalise("Graph Analysis") == "graph analysis"
    assert kw.normalise("Class") == "class"


def test_repeats_and_noise_are_dropped():
    assert kw.terms_of("Big Data; big data; see [12]; a") == ["big data"]


def test_title_case_list_without_separators_is_dropped_not_guessed():
    assert kw.terms_of("Machine Learning Deep Learning Graph Neural Networks") == []


def test_variants_of_one_term_become_the_same_keyword():
    assert kw.normalise("data-mining") == kw.normalise("Data Mining")
    assert kw.normalise("LLMs") == kw.normalise("Large Language Models")
    assert kw.normalise("GNN") == kw.normalise("Graph Neural Network")
