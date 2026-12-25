# BIRD STRIKER

Panda3D で作ったフライトゲームです。
発泡スチロールの鳥型 FPV 機を飛ばして、飛んでくる機体に突っ込みます。スコアを競う通常飛行と、電力無制限で飛び回れる自由飛行があります。

![](docs/screenshots/title.jpg)

## 起動（Windows）

Python 3.12（か 3.13）、または `uv` が必要です。

1. [ZIP](https://github.com/yotamaaikich/Bard-Stryker/archive/refs/heads/main.zip) を落として解凍
2. `play.bat` をダブルクリック（初回だけ `.venv` の準備が走ります）

## 操作

- マウス移動 / `W` `A` `S` `D` / `Q` `E` : 操縦（`S` 長押しで宙返り）
- 左クリック長押し / `Space` : ブースト
- 右クリック : 機体をスルー（自由飛行中はポーズ）
- `V` / 中央クリック : 視点切替（自由飛行）
- `C` 長押し : 外カメラで軌跡を見る（自由飛行）
- `Esc` : ポーズ / 戻る

## スクリーンショット

![](docs/screenshots/takeoff.jpg)
![](docs/screenshots/bank.jpg)
![](docs/screenshots/free-flight.jpg)

## 開発用

```powershell
uv run --locked python main.py
uv run --locked python -m pytest -q
```
