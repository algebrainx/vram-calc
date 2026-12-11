# vram-calc

Läuft dieses LLM auf meinem Rechner, mit welcher Quantisierung und wie viel Kontext?

Eine einzelne Datei (`vramcalc.py`), keine Abhängigkeiten (nur Python-Standardbibliothek, 3.8+). Für lokale Inferenz (llama.cpp, Ollama, LM Studio, vLLM) und Fine-Tuning (full, LoRA, QLoRA).

**Alle Werte sind Schätzungen (ca. +-10-15 %).** Der reale Verbrauch hängt vom Backend, Treiber und Modell ab. Alle Größen in GiB (1024^3 Byte).

```
python vramcalc.py estimate llama3.1-8b --quant q4_k_m --ctx 8192 --gpu "RTX 4090" --ram 32
python vramcalc.py context Llama-3.1-8B     # Speicherbedarf von 2k bis 128k Kontext
python vramcalc.py fit --vram 16 --ram 32
python vramcalc.py train llama3.1-8b --method qlora --grad-ckpt --vram 24
python vramcalc.py gpus
python vramcalc.py models
```

- `MODEL`: Preset (unscharf, z. B. `llama3.1-8b`), Parameterzahl (`7B`, grobe Schätzung) oder Pfad zu einer Hugging-Face-`config.json`.
- `--detect` erkennt die GPU per `nvidia-smi` (bzw. Apple Unified Memory), `--json` gibt maschinenlesbare Ausgabe.
- Exit-Codes: 0 ok, 1 passt nicht, 2 Eingabefehler.
- Formeln: Gewichte = Parameter * Bits/8; KV-Cache = 2 * Layer * KV-Heads * Head-Dim * Kontext * Batch * Bytes pro Element. Details und Annahmen in der [englischen README](README.md).
- Tests: `python -m unittest discover -s tests`

Lizenz: MIT.
