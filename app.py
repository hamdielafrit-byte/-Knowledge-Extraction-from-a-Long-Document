from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Define the Source Document
document = (
    "The Eiffel Tower, located in Paris, France, was constructed between 1887 and 1889 "
    "as the entrance arch to the 1889 World’s Fair. It was designed by Gustave Eiffel’s "
    "engineering company and initially faced criticism from artists and intellectuals "
    "who considered it an eyesore. Today, the Eiffel Tower is one of the most visited "
    "monuments in the world, attracting over 7 million visitors annually. In 2015, "
    "special lighting systems were added to enhance its nighttime appearance and "
    "improve energy efficiency."
)

# 2. Initialize the Ollama Model (using llama3 as an example)
# Make sure you have pulled the model locally via: ollama run llama3
llm = OllamaLLM(model="llama3.2:1b", temperature=0)

print("--- TASK 1: Splitting Strategy (Fixed-size with overlap) ---")
# Because the text is short, we use a small chunk size to demonstrate the split.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20,
    length_function=len,
)
chunks = text_splitter.split_text(document)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:\n{chunk}\n")

print("--- TASK 2: Key Fact Extraction ---")
fact_prompt = f"""
You are a precise data extraction assistant. 
Extract all key facts (dates, places, people, numbers, events) from the following text.
Format the output as bullet points.

Text:
{document}
"""
facts_output = llm.invoke(fact_prompt)
print(facts_output)

print("\n--- TASK 3: Short Summary ---")
summary_prompt = f"""
Write a concise, one-sentence summary of the following document.

Text:
{document}
"""
summary_output = llm.invoke(summary_prompt)
print(summary_output)