# BIRD STRIKER

発泡スチロールの鳥型 FPV 機で暴風雨の市街地を飛ぶ、Panda3D 製のフライトゲームです。

![タイトル画面](docs/screenshots/title.jpg)

## 遊び方（Windows）

Python 3.12（または 3.13）、もしくは `uv` が入っていれば動きます。

1. [ZIP をダウンロード](https://github.com/yotamaaikich/Bard-Stryker/archive/refs/heads/main.zip)して解凍する
2. フォルダ内の `play.bat` をダブルクリックする

初回だけ `.venv` と必要パッケージのセットアップが自動で走ります。2 回目以降はそのまま起動します。

## モード

- **通常飛行**: 搭載量とバッテリーを選んで出撃し、飛んでくる機体への命中部位や速度でスコアを競います。
- **自由飛行**: 電力無制限・採点なしで、滑空や宙返りを好きなだけ練習できるモードです。

| 離陸 | 自由飛行 |
|:---:|:---:|
| ![](docs/screenshots/takeoff.jpg) | ![](docs/screenshots/free-flight.jpg) |

| 旋回 | ブースト | 低空飛行 |
|:---:|:---:|:---:|
| ![](docs/screenshots/bank.jpg) | ![](docs/screenshots/city.jpg) | ![](docs/screenshots/street.jpg) |

## 操作

| 入力 | 動作 |
| --- | --- |
| マウス移動 | 操舵（中央に戻すと舵が戻る） |
| W / S | 機首下げ / 上げ（S 長押しで宙返り） |
| A / D | ロール |
| Q / E | 旋回 |
| 左クリック長押し / Space | ブースト |
| 右クリック | 通常飛行: 機体をスルー / 自由飛行: ポーズ |
| V / 中央クリック | 視点切替（自由飛行） |
| C 長押し | 外カメラで翼端の軌跡を見る（自由飛行） |
| Esc | 一時停止 / 戻る |

感度の変更や上下反転はタイトルの「設定」から変えられます。バッテリーが切れてもそのまま滑空できます。
ハイスコアは同じフォルダの `highscore.json` に保存されます。

## 開発・テスト

```powershell
# 起動
uv run --locked python main.py

# テスト
uv run --locked python -m pytest -q
```
