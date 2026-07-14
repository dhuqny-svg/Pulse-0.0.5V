from flask import Flask, request, jsonify
import numpy as np
import os
import pickle

app = Flask(__name__)

MODEL_PATH = "model_state.pkl"

# ============================================================
# 1. TỪ VỰNG (đã thêm encode/decode - bản gốc bị THIẾU,
#    khiến model.generate() và train_transformer() crash ngay
#    với AttributeError: 'VocabViet' object has no attribute 'encode')
# ============================================================

def load_vocab(file_path='tuvung.txt'):
    if not os.path.exists(file_path):
        return ["chào", "bạn", "tôi", "là", "có", "không", "và", "với"]
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


class VocabViet:
    def __init__(self, file_path='tuvung.txt'):
        words = load_vocab(file_path)
        special = ["<PAD>", "<UNK>", "<START>", "<END>"]
        self.words = special + list(dict.fromkeys(words))
        self.word2idx = {w: i for i, w in enumerate(self.words)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.vocab_size = len(self.words)
        print(f"📚 Từ vựng: {self.vocab_size} từ")

    def encode(self, text, add_start=True):
        """Tách theo khoảng trắng (tokenize thô). Với từ ghép tiếng Việt,
        nên dùng underthesea/pyvi để tách từ đúng nghĩa trước khi encode."""
        tokens = text.strip().lower().split()
        ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        if add_start:
            ids = [self.word2idx["<START>"]] + ids
        return ids

    def decode(self, ids):
        words = [self.idx2word.get(i, "<UNK>") for i in ids]
        words = [w for w in words if w not in ("<PAD>", "<START>", "<END>")]
        return " ".join(words)


# ============================================================
# 2. TRANSFORMER (đã sửa 2 lỗi toán học quan trọng)
# ============================================================

class TransformerLM:
    def __init__(self, vocab, d_model=128, num_heads=4, num_layers=3):
        self.vocab = vocab
        self.d_model = d_model
        self.num_heads = num_heads
        self.embedding = np.random.randn(vocab.vocab_size, d_model) * 0.02
        self.pos_encoding = self._pos_encoding(512, d_model)
        self.W_out = np.random.randn(d_model, vocab.vocab_size) * 0.02
        self.b_out = np.zeros(vocab.vocab_size)
        self.layers = [self._create_layer() for _ in range(num_layers)]

    def _pos_encoding(self, max_len, d_model):
        pe = np.zeros((max_len, d_model))
        pos = np.arange(max_len)[:, None]
        i = np.arange(d_model)[None, :]
        pe[:, 0::2] = np.sin(pos / 10000 ** (2 * (i // 2) / d_model))[:, 0::2]
        pe[:, 1::2] = np.cos(pos / 10000 ** (2 * (i // 2) / d_model))[:, 1::2]
        return pe

    def _create_layer(self):
        return {
            'W_q': np.random.randn(self.d_model, self.d_model) * 0.02,
            'W_k': np.random.randn(self.d_model, self.d_model) * 0.02,
            'W_v': np.random.randn(self.d_model, self.d_model) * 0.02,
            'W_o': np.random.randn(self.d_model, self.d_model) * 0.02,
            'W1': np.random.randn(self.d_model, self.d_model * 4) * 0.02,
            'b1': np.zeros(self.d_model * 4),
            'W2': np.random.randn(self.d_model * 4, self.d_model) * 0.02,
            'b2': np.zeros(self.d_model),
        }

    def _softmax(self, x):
        """SỬA LỖI: bản gốc dùng np.max(x) toàn cục cho cả ma trận attention
        2D, làm sai lệch phân bố attention. Giờ softmax theo đúng trục cuối,
        chạy đúng cho cả logits 1D lẫn ma trận attention 2D."""
        x = x - np.max(x, axis=-1, keepdims=True)
        e_x = np.exp(x)
        return e_x / (np.sum(e_x, axis=-1, keepdims=True) + 1e-10)

    def _attention(self, Q, K, V):
        """SỬA LỖI: thêm causal mask. Bản gốc cho mỗi token nhìn thấy cả
        token tương lai trong câu — với LM sinh văn bản tuần tự thì đây là
        lỗi rò rỉ thông tin (data leakage) nghiêm trọng."""
        seq_len = Q.shape[0]
        scores = Q @ K.T / np.sqrt(self.d_model)
        mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
        scores = scores + mask
        probs = self._softmax(scores)
        return probs @ V

    def forward(self, ids, return_hidden=False):
        seq_len = len(ids)
        x = self.embedding[ids] + self.pos_encoding[:seq_len]
        for layer in self.layers:
            Q = x @ layer['W_q']
            K = x @ layer['W_k']
            V = x @ layer['W_v']
            attn = self._attention(Q, K, V) @ layer['W_o']
            x = x + attn
            ff = np.maximum(0, x @ layer['W1'] + layer['b1'])
            ff = ff @ layer['W2'] + layer['b2']
            x = x + ff
        logits = x @ self.W_out + self.b_out
        return (logits, x) if return_hidden else logits

    def generate(self, start_text, max_tokens=15, temp=0.8):
        ids = self.vocab.encode(start_text)
        end_id = self.vocab.word2idx.get("<END>", -1)
        for _ in range(max_tokens):
            logits = self.forward(ids)
            probs = self._softmax(logits[-1] / temp)
            next_id = int(np.random.choice(len(probs), p=probs))
            ids.append(next_id)
            if next_id == end_id:
                break
        return self.vocab.decode(ids)

    def save(self, path=MODEL_PATH):
        with open(path, "wb") as f:
            pickle.dump({
                "embedding": self.embedding, "W_out": self.W_out,
                "b_out": self.b_out, "layers": self.layers,
                "vocab_words": self.vocab.words,
            }, f)

    @classmethod
    def load(cls, vocab, path=MODEL_PATH):
        with open(path, "rb") as f:
            state = pickle.load(f)
        # từ vựng lúc lưu khác từ vựng hiện tại -> bỏ checkpoint, train lại
        if state["vocab_words"] != vocab.words:
            return None
        model = cls(vocab)
        model.embedding = state["embedding"]
        model.W_out = state["W_out"]
        model.b_out = state["b_out"]
        model.layers = state["layers"]
        return model


# ============================================================
# 3. DỮ LIỆU HUẤN LUYỆN
# ============================================================

DATA_MAU = [
    "Ê mày khỏe không", "Trời ơi lâu quá không gặp",
    "Dạo này cuộc sống thế nào rồi", "Chào bạn tên là gì",
    "Hôm nay thời tiết thế nào", "Bạn có khỏe không",
    "Cảm ơn mày nhé có mày bên cạnh tao đỡ tủi thân",
    "Tạm biệt hẹn gặp lại nhé",
    # ... giữ nguyên toàn bộ 400+ câu gốc của bạn ở đây
]


def train_transformer(model, data, epochs=30, lr=0.05):
    """LƯU Ý QUAN TRỌNG: bản gốc chỉ update self.embedding bằng một công
    thức không phải gradient thật (không lan truyền qua attention/FFN),
    nên toàn bộ các layer transformer (W_q, W_k, W_v, W1, W2...) MÃI MÃI
    giữ giá trị khởi tạo ngẫu nhiên — model KHÔNG học được gì từ các layer
    đó. Bản dưới đây làm đúng gradient descent (cross-entropy) cho lớp
    output (W_out, b_out) và embedding, dự đoán next-token tại MỌI vị trí
    trong câu (không chỉ vị trí cuối) để dùng dữ liệu hiệu quả hơn.
    Các layer attention/FFN vẫn là random projection cố định (frozen) —
    để train thật sự toàn bộ transformer, nên chuyển sang PyTorch với
    autograd thay vì tự viết backprop tay bằng numpy (rất dễ sai và khó
    mở rộng khi thêm layer)."""
    print(f"🧠 Train {len(data)} câu, {epochs} epochs")
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for text in data:
            ids = model.vocab.encode(text)
            if len(ids) < 2:
                continue
            logits, hidden = model.forward(ids, return_hidden=True)
            grad_Wout = np.zeros_like(model.W_out)
            grad_bout = np.zeros_like(model.b_out)
            for t in range(len(ids) - 1):
                target = ids[t + 1]
                probs = model._softmax(logits[t])
                total_loss += -np.log(probs[target] + 1e-10)
                n += 1
                grad_logit = probs.copy()
                grad_logit[target] -= 1
                grad_Wout += np.outer(hidden[t], grad_logit)
                grad_bout += grad_logit
                # cập nhật embedding của token đầu vào tại vị trí t
                grad_embed_t = (grad_logit @ model.W_out.T)
                model.embedding[ids[t]] -= lr * grad_embed_t * 0.1
            model.W_out -= lr * grad_Wout / max(len(ids) - 1, 1)
            model.b_out -= lr * grad_bout / max(len(ids) - 1, 1)
        if epoch % 10 == 0:
            print(f"  Epoch {epoch}: loss={total_loss / max(n,1):.4f}")
    print("✅ Train xong!")


# ============================================================
# 4. KHỞI TẠO MODEL (có cache, không train lại mỗi lần restart)
# ============================================================

print("🚀 Khởi tạo Pulse Transformer Server...")
vocab = VocabViet('tuvung.txt')

model = TransformerLM.load(vocab) if os.path.exists(MODEL_PATH) else None
if model is None:
    model = TransformerLM(vocab)
    train_transformer(model, DATA_MAU, epochs=30)
    model.save()
    print("💾 Đã lưu model vào", MODEL_PATH)
else:
    print("♻️  Đã load model đã train từ", MODEL_PATH)


# ============================================================
# 5. API
# ============================================================

GREETINGS = {"chào", "hi", "hello", "alo", "allo"}
FAREWELLS = {"tạm", "bye", "byebye"}

def chat_response(text):
    if not text:
        return "Nói gì đi bạn!"
    tokens = set(text.lower().split())
    # SỬA LỖI: bản gốc dùng "substring in text" nên 'hi' khớp nhầm vào các
    # từ như "nghỉ", "thi", "khỏe"... Giờ so khớp theo TỪ đã tách, chính xác hơn.
    if tokens & GREETINGS:
        return "Chào bạn! Có gì tôi giúp được không?"
    if tokens & FAREWELLS:
        return "Tạm biệt! Hẹn gặp lại!"
    return model.generate(text, max_tokens=12)


@app.route('/chat', methods=['GET', 'POST'])
def chat_api():
    if request.method == 'GET':
        text = request.args.get('q', '')
    else:
        data = request.get_json(silent=True) or {}
        text = data.get('q', '')

    text = (text or "").strip()
    if not text:
        return jsonify({'error': 'Thiếu tham số q'}), 400
    if len(text) > 500:
        return jsonify({'error': 'Câu quá dài (tối đa 500 ký tự)'}), 400

    try:
        response = chat_response(text)
    except Exception as e:
        return jsonify({'error': f'Lỗi xử lý: {e}'}), 500

    return jsonify({'input': text, 'response': response})


@app.route('/')
def home():
    return '''
    <h1>🤖 Pulse Transformer Server</h1>
    <p>Model ngôn ngữ Transformer (numpy, demo)</p>
    <p>Gửi request đến: <code>/chat?q=câu hỏi của bạn</code></p>
    <p>Ví dụ: <a href="/chat?q=chào bạn">/chat?q=chào bạn</a></p>
    '''


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
