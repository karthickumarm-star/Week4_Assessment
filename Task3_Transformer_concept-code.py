
import numpy as np
import matplotlib.pyplot as plt
import math

X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
])

Q = X
K = X
V = X

def softmax(x):
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)

scores = Q @ K.T / math.sqrt(4)
attention = softmax(scores)
output = attention @ V

print("Attention Weights:")
print(np.round(attention, 2))
print("Row Sums:", attention.sum(axis=1))
print("Output:")
print(np.round(output, 2))

head1 = softmax(Q[:, :2] @ K[:, :2].T / math.sqrt(2)) @ V[:, :2]
head2 = softmax(Q[:, 2:] @ K[:, 2:].T / math.sqrt(2)) @ V[:, 2:]

combined = np.concatenate((head1, head2), axis=1)
final_output = combined @ np.eye(4)

print("\nMulti Head Output:")
print(np.round(final_output, 2))

position = np.zeros((10, 8))

for pos in range(10):
    for i in range(8):
        angle = pos / (10000 ** (2 * (i // 2) / 8))
        if i % 2 == 0:
            position[pos, i] = math.sin(angle)
        else:
            position[pos, i] = math.cos(angle)

print("\nPositional Encoding Shape:", position.shape)

plt.imshow(position, cmap="viridis", aspect="auto")
plt.colorbar()
plt.savefig("positional_encoding.png")
plt.show()

try:
    from transformers import pipeline

    bert = pipeline("fill-mask", model="google-bert/bert-base-uncased")
    print("\nBERT Result:")
    print(bert("Artificial intelligence is [MASK].")[0]["sequence"])

    gpt = pipeline("text-generation", model="openai-community/gpt2")
    result = gpt("Artificial intelligence is", max_new_tokens=20,
                 do_sample=False)

    print("\nGPT-2 Result:")
    print(result[0]["generated_text"])

except Exception as e:
    print("Model Error:", e)

print("\n1. Encoder models understand input text.")
print("2. BERT is an encoder model.")
print("3. Decoder models generate new text.")
print("4. GPT-2 is a decoder model.")
print("5. Transformers use attention to understand relationships.")
print("6. Transformers replaced RNNs because they support parallel processing.")

print("\nTask 3 Completed!")
