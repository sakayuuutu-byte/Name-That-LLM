"""
RAG (Retrieval-Augmented Generation) の最小実装デモ

流れ:
  1. 文書をチャンク（小さな断片）に分割してインデックス化（ここでは TF-IDF ベクトル）
  2. 質問をベクトル化し、コサイン類似度で関連チャンクを上位 k 件検索
  3. 検索結果をプロンプトに埋め込み、LLM に回答を生成させる
     - Claude API が使える環境なら Claude で生成
     - 使えない環境では「最も関連する文」を返す簡易版で代用
"""
import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------------------------------------
# 0. 知識ベース（本来は社内文書・マニュアル・PDF などを読み込む）
# ------------------------------------------------------------
DOCUMENTS = {
    "休暇規程": (
        "年次有給休暇は入社6か月後に10日付与される。"
        "その後は1年ごとに付与日数が増え、最大20日となる。"
        "未使用の有給休暇は翌年度まで繰り越せるが、2年で時効により消滅する。"
    ),
    "経費精算": (
        "経費精算は発生した月の翌月10日までに申請すること。"
        "5万円を超える支出は事前に上長の承認が必要である。"
        "領収書は電子データでの提出も認められる。"
    ),
    "リモートワーク": (
        "リモートワークは週3日まで認められる。"
        "業務開始時と終了時にはチャットで報告すること。"
        "自宅の通信費として月3000円の手当が支給される。"
    ),
    "セキュリティ": (
        "パスワードは12文字以上とし、90日ごとに変更すること。"
        "社外に持ち出すPCはディスク暗号化を必須とする。"
        "不審なメールを受け取った場合は情報システム部に転送すること。"
    ),
}


# ------------------------------------------------------------
# 1. チャンク分割 & インデックス作成
# ------------------------------------------------------------
def split_into_chunks(docs: dict[str, str]) -> list[dict]:
    """文書を「。」で区切って 1 文 = 1 チャンクにする（実運用では数百文字単位が多い）"""
    chunks = []
    for title, text in docs.items():
        for sentence in re.split(r"(?<=。)", text):
            if sentence.strip():
                chunks.append({"source": title, "text": sentence.strip()})
    return chunks


class Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        # 日本語は単語区切りがないので「文字 2〜3-gram」でベクトル化する簡易手法
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 3))
        self.matrix = self.vectorizer.fit_transform(c["text"] for c in chunks)

    # --------------------------------------------------------
    # 2. 検索
    # --------------------------------------------------------
    def search(self, query: str, k: int = 3) -> list[tuple[float, dict]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        top = scores.argsort()[::-1][:k]
        return [(float(scores[i]), self.chunks[i]) for i in top]


# ------------------------------------------------------------
# 3. プロンプト構築 & 生成
# ------------------------------------------------------------
def build_prompt(question: str, hits: list[tuple[float, dict]]) -> str:
    context = "\n".join(
        f"[{i + 1}] ({c['source']}) {c['text']}" for i, (_, c) in enumerate(hits)
    )
    return (
        "以下の参考資料だけを根拠に質問に答えてください。"
        "資料に答えがなければ「資料からは分かりません」と答え、"
        "使った資料の番号を [1] のように示してください。\n\n"
        f"# 参考資料\n{context}\n\n# 質問\n{question}"
    )


def generate_with_claude(prompt: str) -> str:
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY か `ant auth login` の認証情報を使う
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        output_config={"effort": "low"},  # 短い Q&A なので軽め
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # 安全分類器で断られた場合に別モデルで再実行
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "(回答が拒否されました)"
    return "".join(b.text for b in response.content if b.type == "text")


def generate_fallback(hits: list[tuple[float, dict]]) -> str:
    """LLM が使えない場合の代用: 一番関連度が高いチャンクをそのまま返す"""
    score, best = hits[0]
    if score < 0.05:
        return "資料からは分かりません"
    return f"{best['text']} [1]（出典: {best['source']}）"


def answer(question: str, retriever: Retriever, use_llm: bool) -> None:
    hits = retriever.search(question, k=3)
    print(f"\n質問: {question}")
    print("検索結果:")
    for score, c in hits:
        print(f"  {score:.3f}  ({c['source']}) {c['text']}")

    prompt = build_prompt(question, hits)
    if use_llm:
        print("回答(Claude):", generate_with_claude(prompt))
    else:
        print("回答(簡易版):", generate_fallback(hits))


if __name__ == "__main__":
    use_llm = "--llm" in sys.argv
    retriever = Retriever(split_into_chunks(DOCUMENTS))
    print(f"チャンク数: {len(retriever.chunks)}")

    for q in [
        "有給休暇は何日もらえますか？",
        "経費の申請期限はいつ？",
        "在宅勤務の手当はいくら？",
        "社員食堂は何時から？",  # 資料にない質問
    ]:
        answer(q, retriever, use_llm)

    if not use_llm:
        print("\n※ --llm を付けると Claude API で回答を生成します")
