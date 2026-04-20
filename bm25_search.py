#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: bm25_search.py
# SPECIFICATION: BM25-based search engine with Average Precision evaluation
# FOR: CS 5180- Assignment #4
# TIME SPENT: --
#-----------------------------------------------------------*/

# importing required libraries
import pandas as pd

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------
# Helper function: tokenize text and remove stopwords only
# ---------------------------------------------------------
def preprocess(text):
    # 1. convert text to lowercase
    tokens = text.lower().split()
    # 2. remove stopwords only
    filtered = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    # 3. return the filtered tokens
    return filtered


# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
docs_df       = pd.read_csv("docs.csv")
queries_df    = pd.read_csv("queries.csv")
relevance_df  = pd.read_csv("relevance_judgments.csv")


# ---------------------------------------------------------
# 2. Build the BM25 index for the documents
# ---------------------------------------------------------
# 1. preprocess each document (remove stopwords only)
tokenized_docs = [preprocess(text) for text in docs_df["text"]]

# 2. create the BM25 model
bm25 = BM25Okapi(tokenized_docs)

# keep a list of doc_ids aligned with the tokenized_docs list
doc_ids = docs_df["doc_id"].tolist()


# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
ap_scores = {}   # { query_id: AP }

for _, row in queries_df.iterrows():
    query_id   = row["query_id"]
    query_text = row["query_text"]

    # 1. preprocess the query
    tokenized_query = preprocess(query_text)

    # 2. compute BM25 scores for all documents
    scores = bm25.get_scores(tokenized_query)

    # 3. rank documents by score in descending order
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranked_doc_ids = [doc_ids[i] for i in ranked_indices]

    # 4. retrieve the relevant documents for this query
    relevant_docs = set(
        relevance_df[
            (relevance_df["query_id"] == query_id) &
            (relevance_df["judgment"] == "R")
        ]["doc_id"]
    )

    # ---------------------------------------------------------
    # 4. Compute Average Precision (AP)
    # ---------------------------------------------------------
    num_relevant   = len(relevant_docs)
    if num_relevant == 0:
        ap_scores[query_id] = 0.0
        continue

    relevant_found = 0
    precision_sum  = 0.0

    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_docs:
            relevant_found += 1
            precision_at_rank = relevant_found / rank
            precision_sum    += precision_at_rank

    ap = precision_sum / num_relevant
    ap_scores[query_id] = ap


# ---------------------------------------------------------
# 5. Sort queries by AP in descending order
# ---------------------------------------------------------
sorted_queries = sorted(ap_scores.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------
# 6. Print the sorted queries and their AP scores
# ---------------------------------------------------------
print("====================================================")
print("Queries sorted by Average Precision (AP):")
print("====================================================")
for query_id, ap in sorted_queries:
    print(f"  Query {query_id}: AP = {ap:.4f}")
print("====================================================")
