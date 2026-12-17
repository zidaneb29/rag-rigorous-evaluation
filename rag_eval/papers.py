"""Short attributed adaptations of ACL publications. Only the entries here are selectable."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Paper:
    title: str
    authors: str
    year: int
    acl: str
    sections: tuple[tuple[str, str], ...]
    pages: tuple[int, ...]
    questions: tuple[str, ...]

    @property
    def source(self):
        return f"https://aclanthology.org/{self.acl}/"

    def page_url(self, chunk_id):
        return f"{self.source[:-1]}.pdf#page={self.pages[int(chunk_id)]}"


# Example questions target the first sections in order. PDF pages are one-based.
PAPERS = MappingProxyType({
    "bert": Paper(
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova", 2019, "N19-1423",
        (
            ("Masked language modeling", "BERT selects 15% of WordPiece token positions at random for prediction. "
             "The masked language model learns to recover the original tokens at those positions from context."),
            ("Model sizes", "BERT Base has 12 layers, 12 attention heads per layer and 110 million parameters. "
             "BERT Large has 24 layers, 16 heads per layer and 340 million parameters."),
            ("Pre-training data", "The pre-training corpora were BooksCorpus (800 million words) and English "
             "Wikipedia (2.5 billion words). The authors kept running text and excluded lists, tables and headings."),
            ("Input corruption", "Of the positions chosen for prediction, 80% receive a mask marker, 10% receive "
             "a random token and 10% retain the original token. This reduces reliance on a marker absent at fine-tuning."),
            ("Next sentence prediction", "For half the pre-training sentence pairs the second sentence follows "
             "the first in the source. For the other half the researchers draw a random sentence from the corpus."),
            ("Architecture", "Bidirectional self-attention lets BERT incorporate context on both sides of a "
             "token. The original GPT comparison model restricts attention to the left context and current token."),
        ), (4, 3, 5, 4, 4, 3),
        ("What percentage of WordPiece positions are selected for prediction?",
         "How many layers and parameters does BERT Large have?", "Which pre-training corpora did BERT use?")),
    "sbert": Paper(
        "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
        "Nils Reimers and Iryna Gurevych", 2019, "D19-1410",
        (
            ("Pooling", "Sentence-BERT uses mean pooling by default to produce one vector per sentence. "
             "The authors also tested the first classification token and a maximum over token representations."),
            ("Search time", "Finding the closest pair among 10,000 sentences required roughly 65 hours for "
             "pairwise BERT scoring in the authors’ example. SBERT encoded the sentences in about five seconds "
             "and compared vectors in about 0.01 seconds."),
            ("Training data", "For natural language inference training the researchers combined SNLI with "
             "MultiNLI. The two datasets contain about 570,000 and 430,000 sentence pairs respectively."),
            ("Similarity", "SBERT encodes sentences independently using shared weights. Cosine similarity "
             "compares the resulting vectors, so the same sentence embedding can be reused across comparisons."),
            ("Optimization", "The inference classifier was fine-tuned for one epoch using Adam, batches of "
             "16 and a learning rate of 0.00002. Linear warm-up covered the first 10% of training."),
            ("Classification", "The classification objective combines both sentence embeddings and their "
             "elementwise absolute difference. A learned projection and softmax produce label probabilities."),
        ), (3, 2, 4, 3, 4, 3),
        ("Which pooling strategy was the default?", "How long did the search over 10,000 sentences take?",
         "Which inference datasets did the researchers combine?")),
    "dpr": Paper(
        "Dense Passage Retrieval for Open-Domain Question Answering",
        "Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, "
        "Danqi Chen and Wen-tau Yih", 2020, "2020.emnlp-main.550",
        (
            ("Passage construction", "The researchers split Wikipedia articles into non-overlapping passages "
             "of 100 words, yielding 21,015,324 passages. Each passage was prefixed with the article title and a separator."),
            ("Natural Questions results", "On Natural Questions, top-20 retrieval accuracy reached 78.4% for "
             "the single-dataset DPR model compared with 59.1% for BM25. These are passage retrieval scores."),
            ("Encoders", "DPR uses two separate uncased BERT Base encoders for questions and passages. Each "
             "encoder produces a 768-dimensional vector from the classification token."),
            ("Scoring", "DPR ranks passages by the dot product between the question vector and each passage "
             "vector. The authors chose this simple scoring function after comparing other similarity measures."),
            ("Negative examples", "The best training setup reused positive passages for other questions in "
             "the same batch as negatives and added one BM25 negative per question."),
            ("Source corpus", "The corpus came from the English Wikipedia dump dated December 20, 2018. "
             "Preprocessing removed tables, infoboxes, lists and disambiguation pages."),
        ), (4, 5, 3, 3, 3, 4),
        ("How many words were in each Wikipedia passage?", "How did DPR compare with BM25 on Natural Questions?",
         "What encoders and vector dimensions did DPR use?")),
})
