import pandas as pd
import faiss
import pickle
from sentence_transformers import SentenceTransformer

def setup_knowledge_base():
    # Create or load data
    data = {
        "question": ["how to control rice blast", "fertilizer for tomatoes"],
        "answer": ["Use Tricyclazole 75 WP.", "Apply NPK 10:26:26."]
    }
    df = pd.DataFrame(data)
    df.to_csv("kcc_dataset.csv", index=False)

    # Build Index
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['question'].tolist())
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # Save
    faiss.write_index(index, "kcc_index.faiss")
    with open("metadata.pkl", "wb") as f:
        pickle.dump(df.to_dict('records'), f)

if __name__ == "__main__":
    setup_knowledge_base()