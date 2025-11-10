
import time
import argparse
from langchain_community.llms.fake import FakeListLLM

def stop_words(text):
    stopwords = {"it","is", "the", "and", "a", "an", "in", "on", "of", "to","you","at","that"}
    words = text.split()
    filtered_word = []
    for w in words:
        if w.lower() not in stopwords:
            filtered_word.append(w)
    # print(f"filter words---{filtered_word}")
    return " ".join(filtered_word)

def lowercase(text):
    return text.lower()

def sentence_count(text):
    sentences = text.split('.') 
    count = 0
    for s in sentences:
        if s.strip():
            count += 1
    # print(f"count---{count}")
    return f"total sentence count: {count}"
def task8(text, trace=False):
    start_time = time.time()
    llm = FakeListLLM(
        responses=[
            lowercase(text),
            stop_words(lowercase(text)),
            sentence_count(stop_words(lowercase(text)))
        ]
    )
    if trace:
        print("Flow of code : Input -> Lowercase -> Remove Stopwords -> Sentence Count -> Output")
    print("\nLowercase:")
    res1 = llm.generate([text]).generations[0][0].text
    print(f"Input: {text}\n Output: {res1}")
    print("\nRemove_stopwords:")
    res2 = llm.generate([res1]).generations[0][0].text
    print(f"Input: {res1}\n Output: {res2}")
    print("\nSentence_count:")
    res3 = llm.generate([res2]).generations[0][0].text
    print(f"Input: {res2}\n Output: {res3}")

    end_time = time.time()
    print("\nTotal Execution Time: {:.4f} seconds".format(end_time - start_time))

parser = argparse.ArgumentParser()
parser.add_argument("--trace", action="store_true")
parser.add_argument("--input", type=str, required=True)
args = parser.parse_args()
task8(args.input, trace=args.trace)


