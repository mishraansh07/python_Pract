#Sentance creation using NLP and Transformers
from bs4 import BeautifulSoup
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


sentences = ["""Since you might be looking to test that Golang text analyzer or simply need a focused "corpus" for a project, here is a 500-word piece. It blends technical theory, the philosophy of programming, and the human element of building systems.The Architecture of Intent: From Syntax to SimulationThe act of programming is often described as a dialogue between human logic and machine execution. At the surface level, it is about syntax—semicolons in C++, indentation in Python, or the clean, minimalist structure of Golang. But beneath the keywords lies the "Architecture of Intent." When a developer chooses Go for a backend system, they aren't just choosing a language; they are choosing a philosophy of simplicity and concurrency. The use of goroutines allows for a highly efficient distribution of tasks, mimicking the way a complex organization handles simultaneous demands without collapsing under its own weight.In the realm of Artificial Intelligence, this logic takes a more mathematical form. We move from explicit instructions to learned patterns. A simple neural network, designed to predict a linear relationship like $y = 2x + 5$, serves as the "Hello World" of Machine Learning. By calculating gradients and updating weights, the machine slowly "understands" the underlying function. This transition from hard-coded rules to emergent intelligence is what powers modern wonders, from Small Language Models (SLMs) that can generate biting sarcasm to "MarketMind" systems that scan the horizon of global finance.However, the digital world does not exist in a vacuum. It is deeply intertwined with our personal narratives. We see this in the way we use technology to document our lives—whether it’s writing a detailed history in LaTeX titled "Where My Pride Softens" to honor a long-standing relationship with someone like Aastha or simulating the rise and fall of the "Kaushik Dynasty" in a grand strategy game. These projects are more than just exercises in code; they are digital monuments to our memories and our imagination.For a first-year student navigating the rigors of a B.Tech in CSE, the challenge is often balancing the breadth of the field. One moment you are debugging a C++ pointer, the next you are practicing Spanish vocabulary or analyzing the defensive line of a football match. This "distraction" is actually a form of cross-training. The ability to see patterns in a sports strategy often translates to better algorithmic thinking. The discipline required to maintain an 8.27 SGPA is the same discipline needed to fine-tune a model for a research paper accepted by SSRN.As we look toward the future, the goal remains the same: to build tools that matter. Whether it is DrishtiAI providing better vision or a Go-based text analyzer providing better insights, we are all just trying to make the "black box" of the world a little more transparent. Every line of code is a step toward that clarity."""
            ]

stopWords = [
    # Determiners
    "the", "a", "an", "this", "that", "these", "those", "each", "every", "either", "neither",

    # Prepositions
    "of", "in", "to", "for", "with", "on", "at", "from", "by", "about", "as", "into",
    "through", "after", "over", "between", "out", "against", "during", "without",
    "before", "under", "around", "among",

    # Conjunctions
    "and", "but", "or", "so", "yet", "nor", "for", "while", "because", "although",
    "if", "unless", "since",

    # Pronouns
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours",
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
    "their", "theirs", "who", "whom", "whose", "which", "what",

    # Auxiliary Verbs (State of Being)
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must",

    # Common Adverbs & Particles
    "not", "no", "just", "only", "very", "too", "also", "quite", "then", "now", "well"
]

cleaned_sentences = []
for sentence_text in sentences: # Iterate through each string in the 'sentences' list
    words = sentence_text.lower().split() # Convert to lowercase and split into words
    filtered_words = []
    for word in words:
        if word not in stopWords: # Check if word is NOT in stopWords
            filtered_words.append(word)
    cleaned_sentences.append(" ".join(filtered_words)) # Join filtered words back into a sentence

tokenizer = Tokenizer(num_words=100, oov_token="<OOV>")
tokenizer.fit_on_texts(cleaned_sentences) # Use the cleaned sentences for tokenization

wordIndex = tokenizer.word_index
print("Word Index:\n", wordIndex)

sequences = tokenizer.texts_to_sequences(cleaned_sentences) # Use the cleaned sentences
print("Sequences:\n", sequences)

padSequences = pad_sequences(sequences, padding = 'post')
print("Pad Sequences:\n", padSequences)
