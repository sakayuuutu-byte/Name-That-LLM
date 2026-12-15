"""
LoRA (Low-Rank Adaptation) の最小実装デモ

流れ:
  1. 「事前学習済みモデル」の代わりに、タスクAで普通に学習した小さなMLPを用意
  2. その重みを凍結し、各 Linear 層に LoRA アダプタ (A, B) を差し込む
  3. 別のタスクB で LoRA のパラメータだけを学習
  4. 学習可能パラメータ数の比較と、重みのマージ (W + BA) を確認
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ------------------------------------------------------------
# LoRA 付き Linear 層
# ------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        # 元の重みは凍結（勾配を計算しない）
        for p in self.base.parameters():
            p.requires_grad = False

        in_f, out_f = base.in_features, base.out_features
        self.r = r
        self.scaling = alpha / r

        # 低ランク分解: ΔW = B @ A   (out×r) @ (r×in)
        # A は小さなランダム値、B はゼロで初期化 → 学習開始時は ΔW = 0
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        self.merged = False

    def forward(self, x):
        out = self.base(x)  # W x + b（凍結済み）
        if not self.merged:
            # x → A で r 次元に圧縮 → B で out 次元へ戻す
            out = out + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return out

    @torch.no_grad()
    def merge(self):
        """推論用: ΔW を元の重みに足し込み、追加の計算コストをゼロにする"""
        if not self.merged:
            self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True


def inject_lora(model: nn.Module, r=4, alpha=8.0):
    """モデル内の nn.Linear をすべて LoRALinear に置き換える"""
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            setattr(model, name, LoRALinear(child, r, alpha))
        else:
            inject_lora(child, r, alpha)
    return model


# ------------------------------------------------------------
# おもちゃのデータとモデル
# ------------------------------------------------------------
def make_task(n, shift):
    """2次元の点を 3 クラスに分類。shift でタスクの性質を変える"""
    x = torch.randn(n, 2) * 2
    angle = torch.atan2(x[:, 1], x[:, 0]) + shift
    y = ((angle % (2 * torch.pi)) / (2 * torch.pi / 3)).long()
    return x, y


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 3)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def train(model, x, y, epochs, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


@torch.no_grad()
def accuracy(model, x, y):
    return (model(x).argmax(1) == y).float().mean().item()


def count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    xa, ya = make_task(2000, shift=0.0)   # 事前学習タスク
    xb, yb = make_task(2000, shift=1.0)   # 下流タスク（境界が回転している）
    xb_test, yb_test = make_task(1000, shift=1.0)

    # 1. 事前学習（全パラメータ）
    model = MLP()
    train(model, xa, ya, epochs=500, lr=1e-2)
    print(f"[事前学習後] タスクB 精度: {accuracy(model, xb_test, yb_test):.3f}")

    # 2. LoRA を差し込む
    inject_lora(model, r=4, alpha=8)
    total, trainable = count(model)
    print(f"総パラメータ {total:,} / 学習対象 {trainable:,} ({trainable / total:.1%})")

    # 3. LoRA パラメータだけでタスクB に適応
    loss = train(model, xb, yb, epochs=500, lr=1e-2)
    acc_before_merge = accuracy(model, xb_test, yb_test)
    print(f"[LoRA学習後] loss={loss:.3f}  タスクB 精度: {acc_before_merge:.3f}")

    # 4. マージしても出力が変わらないことを確認
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    print(f"[マージ後]   タスクB 精度: {accuracy(model, xb_test, yb_test):.3f}")
