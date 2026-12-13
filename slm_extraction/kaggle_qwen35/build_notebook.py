"""Build the standalone Kaggle notebook from its two Python modules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent


HERE = Path(__file__).resolve().parent


def build(
    standalone_repair: bool = False,
    output_name: str | None = None,
    repair_tag: str | None = None,
    preferred_manifest_name: str | None = None,
    expected_summary_text: str | None = None,
):
    cells = []
    default_run_mode = "repair" if standalone_repair else "pilot"
    default_repair_tag = repair_tag or ("v24-repair" if standalone_repair else "v23-repair")
    default_batch_items = 1 if standalone_repair else 2
    default_max_new_tokens = 1024 if standalone_repair else 640
    manifest_summary = expected_summary_text or "371 ID bị từ chối ở lượt trước (`276 scier_test + 75 scier_test_ood + 20 asia84`)"
    target_filename = output_name or ("BTL_Qwen35_Repair_Standalone.ipynb" if standalone_repair else "BTL_Qwen35_Kaggle.ipynb")

    def add(kind, body, tag=None, hidden=False):
        source = dedent(body).strip() + "\n"
        metadata = {"tags": [tag]} if tag else {}
        if hidden:
            metadata["jupyter"] = {"source_hidden": True}
        cell = {
            "id": f"btl-{len(cells):02d}",
            "cell_type": kind, "metadata": metadata, "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def md(body):
        add("markdown", body)

    def code(body, tag=None, hidden=False):
        add("code", body, tag, hidden)

    if standalone_repair:
        md("""
        # BTL Qwen3.5-9B Standalone Repair trên Kaggle (Nhánh B2 · `{default_repair_tag}`)

        Notebook **chạy độc lập 100%** cho {manifest_summary}, **không cần sửa mã ở bất kỳ ô nào**:
        1. Tạo một **Kaggle Dataset riêng tư** từ thư mục `kaggle_dataset_upload/` (gồm **btl_qwen35_inputs.zip** và manifest JSONL tương ứng) rồi gắn qua **Add Input**.
        2. Chọn GPU **T4** hoặc **T4 x2** và bật **Internet** (để tải thư viện & checkpoint `Qwen/Qwen3.5-9B`).
        3. Nhấn **Run All** — notebook tự tìm manifest & inputs trong `/kaggle/input`, chạy `batch=1`, `max_new_tokens=1024`, `repair_mode=True` và xuất **btl_qwen35_{default_repair_tag}_results.zip**.
        4. Tải ZIP kết quả về máy và chạy `python -m scripts.finalize_kaggle_b2` để gộp an toàn (giữ nguyên digest `1.147` gốc) và xuất F1 cuối.
        """)
    else:
        md("""
        # Qwen3.5 trên Kaggle · Thực thể và quan hệ bài báo khoa học

        Notebook trích quan hệ trực tiếp từ văn bản bằng Qwen3.5-9B text-only, chạy 4-bit NF4 trên GPU. Kết quả gồm SciER theo câu và đối chiếu riêng Paper → EVALUATED_ON → Dataset trên 84 bài châu Á.

        1. Import notebook vào Kaggle, tạo một **Dataset riêng tư** chứa **btl_qwen35_inputs.zip** (và **rejected_371_manifest.jsonl** nếu chạy `repair`) rồi gắn qua **Add Input**.
        2. Chọn GPU **T4 x2** nếu có và bật **Internet**. Notebook chỉ dùng một GPU. Internet dùng cho thư viện và tải checkpoint công khai.
        3. **Run All** với `RUN_MODE = "pilot"`. Kiểm bảng độ phủ và dẫn chứng trước khi đổi sang `"full"` hoặc `"repair"`.
        4. Tải **btl_qwen35_results.zip** từ Output. Nếu gần hết giờ, chạy ô Xuất kết quả sau khi dừng ô suy luận để lưu checkpoint.

        Pilot là phép thử trên mẫu con. Chấm đầy đủ dùng hai split test độc lập và 84 bài tham chiếu AI. Đầu vào châu Á là tiêu đề và abstract đã khóa trong dự án.

        [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [Transformers text-only](https://huggingface.co/docs/transformers/v5.9.0/en/model_doc/qwen3_5) · [SciER](https://aclanthology.org/2024.emnlp-main.726/) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
        """)
    code(f"""
    # Ô duy nhất cần sửa để chọn chế độ và model.
    RUN_MODE = "{default_run_mode}"          # "pilot", "full", "repair", hoặc "dry_run" (chỉ tự kiểm CPU)
    REPAIR_MANIFEST_PATH = None # None = tự tìm rejected manifest trong /kaggle/input khi RUN_MODE = "repair"
    PREFERRED_REPAIR_MANIFEST = {preferred_manifest_name!r}
    REPAIR_TAG = "{default_repair_tag}"
    MODEL_VARIANT = "9b"        # "4b" là cấu hình riêng khi thiếu ổ đĩa hoặc VRAM
    KAGGLE_INPUT_ROOT = "/kaggle/input"
    INPUT_PATH = None           # Tự tìm ZIP hoặc thư mục đã giải nén trong /kaggle/input
    RESUME_ZIP = None           # Ví dụ "/kaggle/input/my-btl-resume/btl_qwen35_v24-repair_results.zip"
    RUN_TAG = ""               # Đặt tên mới khi đổi prompt/batch/giới hạn token

    PILOT_DEV_ROWS = 24
    PILOT_ASIA_PAPERS = 8
    FULL_SCIER_SPLITS = ("test", "test_ood")
    RUN_ASIA = True
    BATCH_ITEMS = {default_batch_items}             # Một prompt xử lý tối đa 2 câu/bài (repair luôn ép = 1)
    MAX_PROMPT_TOKENS = 3072
    MAX_NEW_TOKENS = {default_max_new_tokens}
    STOP_AFTER_MINUTES = None  # Ví dụ 40 để dừng giữa các lô và lưu ZIP tiếp tục
    ATTENTION_BACKEND = "sdpa" # Có thể chọn "eager" nếu SDPA gặp lỗi
    """, "config")

    md("## Kiểm dữ liệu và bộ chấm")
    modules = [HERE / "btl_eval.py", HERE / "btl_runner.py"]
    module_hash = hashlib.sha256(b"\n".join(p.read_bytes() for p in [*modules, Path(__file__)])).hexdigest()
    for module in modules:
        code(module.read_text(encoding="utf-8"), module.stem, hidden=True)
    code(f"""
    import gc
    import importlib.metadata
    import os
    import shutil
    import subprocess
    import sys
    from collections import Counter
    from datetime import datetime, timezone
    from zipfile import ZIP_DEFLATED
    try:
        from IPython.display import Markdown, display
    except ImportError:
        Markdown = lambda text: text
        display = lambda *args, **kwargs: None

    NOTEBOOK_CODE_SHA256 = "{module_hash}"
    MODELS = {{
        "9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 21),
        "4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 11),
    }}
    if RUN_MODE not in {{"pilot", "full", "repair", "dry_run"}} or MODEL_VARIANT not in MODELS:
        raise ValueError("Kiểm tra RUN_MODE và MODEL_VARIANT.")
    if not RUN_ASIA and RUN_MODE == "full" and not FULL_SCIER_SPLITS:
        raise ValueError("Chọn ít nhất một tập để chạy.")
    if RUN_TAG and not re.fullmatch(r"[a-zA-Z0-9_-]{{1,40}}", RUN_TAG):
        raise ValueError("RUN_TAG chỉ gồm chữ, số, dấu gạch ngang hoặc gạch dưới.")
    if len(set(FULL_SCIER_SPLITS)) != len(FULL_SCIER_SPLITS) or not set(FULL_SCIER_SPLITS) <= {{"dev", "test", "test_ood"}}:
        raise ValueError("FULL_SCIER_SPLITS chỉ nhận dev, test, test_ood và mỗi tên đúng một lần.")
    if min(BATCH_ITEMS, MAX_PROMPT_TOKENS, MAX_NEW_TOKENS) < 1 or (
        STOP_AFTER_MINUTES is not None and STOP_AFTER_MINUTES <= 0
    ):
        raise ValueError("Các giới hạn lô, token và thời gian phải dương.")
    EFFECTIVE_BATCH = 1 if RUN_MODE == "repair" else BATCH_ITEMS
    EFFECTIVE_NEW_TOKENS = max(MAX_NEW_TOKENS, 896) if RUN_MODE == "repair" else MAX_NEW_TOKENS

    MODEL_ID, MODEL_REVISION, FREE_DISK_GIB = MODELS[MODEL_VARIANT]
    WORK_ROOT = Path("/kaggle/working")
    suffix = "_" + RUN_TAG if RUN_TAG else ""
    RUN_DIR = WORK_ROOT / f"btl_qwen35_{{MODEL_VARIANT}}{{suffix}}"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    INPUT_ROOT, INPUT_MANIFEST = find_inputs(KAGGLE_INPUT_ROOT, Path(tempfile.mkdtemp(prefix="btl-inputs-")), INPUT_PATH)
    scier_rows = {{name: load_scier(INPUT_ROOT / "scier", name) for name in ("dev", "test", "test_ood")}}
    asia_rows = load_asia(INPUT_ROOT)
    assert {{name: len(rows) for name, rows in scier_rows.items()}} == {{"dev": 713, "test": 854, "test_ood": 580}}
    assert len(asia_rows) == 84 and sum(len(row["gold_datasets"]) for row in asia_rows) == 14
    print("SciER", {{name: len(rows) for name, rows in scier_rows.items()}})
    print("Châu Á", len(asia_rows), "bài; 14 cạnh đối chiếu AI")

    # Kiểm parser, offset, quan hệ đúng kiểu và trường hợp trả JSON rỗng tường minh.
    unit_rows = [
        {{"id": "self-test-positive", "text": "We evaluated AlphaRank on BetaBench."}},
        {{"id": "self-test-empty", "text": "The weather was rainy."}},
    ]
    unit_reply = json.dumps({{"items": [
        {{"id": "self-test-positive", "entities": [
            {{"id": "m", "type": "Method", "text": "AlphaRank"}},
            {{"id": "d", "type": "Dataset", "text": "BetaBench"}},
        ], "relations": [
            {{"head": "m", "tail": "d", "label": "Evaluated-With", "quote": "AlphaRank on BetaBench"}},
        ]}},
        {{"id": "self-test-empty", "entities": [], "relations": []}},
    ]}})
    checked, failed = validate_reply(unit_reply, unit_rows, "scier")
    assert len(checked) == 2 and not failed
    assert checked["self-test-positive"]["entities"][0]["start"] == 13
    assert not checked["self-test-empty"]["relations"]
    checked_metric = score_scier([
        {{**unit_rows[0], "gold_entities": {{("Method", "alpharank"), ("Dataset", "betabench")}},
          "gold_relations": {{("Evaluated-With", "Method", "alpharank", "Dataset", "betabench")}}}},
        {{**unit_rows[1], "gold_entities": set(), "gold_relations": set()}},
    ], checked)
    assert checked_metric["strict"]["relations_micro"]["f1"] == 1.0
    print("Kiểm dữ liệu, parser và offset: đạt.")
    """, "input-validation")

    md("""
    ## Nạp mô hình trên GPU

    Bản 9B cần tải khoảng 19,3 GB checkpoint gốc trước khi lượng tử hóa trong bộ nhớ. Cache mô hình nằm ở `/tmp`, còn kết quả ở `/kaggle/working`. Có thể chọn bản 4B nếu phiên Kaggle thiếu ổ đĩa hoặc VRAM. Hai bản có tên chạy và checkpoint riêng.
    """)
    code("""
    PINS = {"transformers": "5.9.0", "accelerate": "1.13.0", "bitsandbytes": "0.49.2"}
    HF_CACHE = Path("/tmp/btl_qwen35_hub")


    def load_gpu_model():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Hãy bật GPU trong Session options của Kaggle và chạy lại.")
        gpu = torch.cuda.get_device_properties(0)
        if gpu.major < 6:
            raise RuntimeError("GPU này chưa đủ khả năng tính toán cho NF4.")
        if torch.cuda.mem_get_info(0)[0] / 2**30 < (9 if MODEL_VARIANT == "9b" else 5):
            raise RuntimeError("VRAM đang thiếu. Khởi động lại phiên GPU hoặc chọn model 4B.")

        HF_CACHE.mkdir(parents=True, exist_ok=True)
        snapshot = HF_CACHE / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / MODEL_REVISION
        index = snapshot / "model.safetensors.index.json"
        weight_files = set()
        if index.is_file():
            weight_files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        cached = (snapshot / "model.safetensors").is_file() or (
            bool(weight_files) and all((snapshot / name).is_file() for name in weight_files)
        )
        if not cached and shutil.disk_usage(HF_CACHE).free / 2**30 < FREE_DISK_GIB:
            raise RuntimeError(f"Cần khoảng {FREE_DISK_GIB} GiB trống cho checkpoint. Có thể chọn bản 4B.")

        install = []
        for package, version in PINS.items():
            try:
                present = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                present = None
            if present != version:
                install.append(f"{package}=={version}")
        if install:
            if any(package in sys.modules for package in PINS):
                raise RuntimeError("Restart Session trước khi đổi phiên bản thư viện đã import.")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *install], check=True)

        from accelerate import init_empty_weights
        from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        torch.manual_seed(42)
        use_bf16 = gpu.major >= 8 and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        hf_kwargs = {"revision": MODEL_REVISION, "cache_dir": str(HF_CACHE), "token": False}
        text_config = Qwen3_5TextConfig.from_pretrained(MODEL_ID, **hf_kwargs)
        with init_empty_weights():
            skeleton = Qwen3_5ForCausalLM(text_config)
        parameters = sum(p.numel() for p in skeleton.parameters())
        del skeleton
        if not 0 < parameters <= 9_000_000_000:
            raise RuntimeError(f"Kiến trúc text-only vượt giới hạn 9B. Số tham số: {parameters:,}")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **hf_kwargs)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
        model, load_info = Qwen3_5ForCausalLM.from_pretrained(
            MODEL_ID, config=text_config, quantization_config=quant, dtype=dtype,
            device_map={"": 0}, attn_implementation=ATTENTION_BACKEND,
            use_safetensors=True, output_loading_info=True, **hf_kwargs,
        )
        problems = {k: load_info[k] for k in ("missing_keys", "mismatched_keys", "error_msgs") if load_info.get(k)}
        if problems:
            raise RuntimeError(f"Trọng số text decoder nạp thiếu hoặc sai. {str(problems)[:500]}")
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("Mô hình chưa được nạp ở chế độ 4-bit.")
        model.eval()
        settings = {
            "id": MODEL_ID, "revision": MODEL_REVISION, "text_parameters_pre_quantization": parameters,
            "quantization": "bnb-nf4-double", "compute_dtype": str(dtype), "attention": ATTENTION_BACKEND,
            "gpu": gpu.name, "gpu_total_gib": round(gpu.total_memory / 2**30, 2), "torch": str(torch.__version__),
            "packages": {name: importlib.metadata.version(name) for name in PINS},
        }
        print(settings)
        return model, tokenizer, settings


    if RUN_MODE == "dry_run":
        print("Dry run CPU hoàn tất phần dữ liệu. Bỏ qua GPU và tải trọng số.")
    else:
        model_key = (MODEL_ID, MODEL_REVISION, ATTENTION_BACKEND)
        if globals().get("_loaded_model_key") != model_key or "model" not in globals():
            globals().pop("model", None)
            globals().pop("tokenizer", None)
            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model, tokenizer, loaded_model = load_gpu_model()
            _loaded_model_key = model_key
        else:
            print("Dùng lại mô hình đã nạp trong phiên Kaggle này.")
    """, "model-load")

    md("## Chạy thử và suy luận theo lô")
    code("""
    def generate_qwen(messages, token_budget):
        import torch
        from transformers import GenerationConfig

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = encoded["input_ids"].shape[-1]
        if length > MAX_PROMPT_TOKENS:
            raise PromptLimit(f"Prompt {length} token vượt giới hạn {MAX_PROMPT_TOKENS}.")
        device = model.get_input_embeddings().weight.device
        encoded = encoded.to(device)
        settings = GenerationConfig(
            max_new_tokens=token_budget, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
        )
        try:
            with torch.inference_mode():
                output = model.generate(**encoded, generation_config=settings, logits_to_keep=1)
        except torch.OutOfMemoryError:
            pass
        else:
            loaded_model["peak_allocated_vram_gib"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 3)
            return tokenizer.decode(output[0, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        del encoded
        gc.collect()
        torch.cuda.empty_cache()
        raise GenerationOOM("CUDA out of memory trong lượt sinh.")


    if RUN_MODE != "dry_run":
        smoke_reply = generate_qwen(make_messages(unit_rows, "scier", repair_mode=(RUN_MODE == "repair")), EFFECTIVE_NEW_TOKENS)
        smoke_results, smoke_errors = validate_reply(smoke_reply, unit_rows, "scier", repair_mode=(RUN_MODE == "repair"))
        if not smoke_results:
            raise RuntimeError(f"Smoke test chưa có JSON hợp lệ. {smoke_errors}")
        print("Smoke GPU", len(smoke_results), "/", len(unit_rows), "dòng hợp lệ")
        for identity, result in smoke_results.items():
            print(identity, [(r["label"], r["quote"]) for r in result["relations"]])
        if smoke_errors:
            print("Dòng lỗi định dạng", smoke_errors)
    """, "smoke-model")
    code("""
    def select_jobs():
        if RUN_MODE == "pilot":
            jobs = [("scier", "dev", stable_sample(scier_rows["dev"], PILOT_DEV_ROWS), len(scier_rows["dev"]))]
            if RUN_ASIA:
                jobs.append(("asia", "asia84", stable_sample(asia_rows, PILOT_ASIA_PAPERS), len(asia_rows)))
            return jobs
        if RUN_MODE == "repair":
            if REPAIR_MANIFEST_PATH:
                manifest_file = Path(REPAIR_MANIFEST_PATH)
                if not manifest_file.exists():
                    raise ValueError("Cần REPAIR_MANIFEST_PATH hợp lệ khi RUN_MODE = 'repair'.")
            else:
                manifest_file = find_repair_manifest(
                    globals().get("KAGGLE_INPUT_ROOT", "/kaggle/input"),
                    None,
                    preferred_name=globals().get("PREFERRED_REPAIR_MANIFEST"),
                )
            manifest_rows = [json.loads(l) for l in manifest_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            seen_rep = set()
            rep_by_split = {}
            for mr in manifest_rows:
                full_id = mr["id"]
                sp_name = mr.get("split")
                if full_id in seen_rep:
                    raise ValueError(f"Duplicate ID in repair manifest: {full_id}")
                seen_rep.add(full_id)
                raw_id = full_id.split("/", 1)[-1] if "/" in full_id else full_id
                rep_by_split.setdefault(sp_name, set()).add(raw_id)
            jobs = []
            matched_total = 0
            for name in FULL_SCIER_SPLITS:
                sp_key = f"scier_{name}"
                want_ids = rep_by_split.get(sp_key, set())
                sub_rows = [r for r in scier_rows[name] if r["id"] in want_ids]
                if len(sub_rows) != len(want_ids):
                    missing_ids = sorted(want_ids - {r["id"] for r in sub_rows})
                    raise ValueError(f"Unknown/wrong-split repair IDs in {sp_key}: {missing_ids[:5]}")
                matched_total += len(sub_rows)
                if sub_rows:
                    jobs.append(("scier", name, sub_rows, len(scier_rows[name])))
            if RUN_ASIA:
                want_asia = rep_by_split.get("asia", set())
                sub_asia = [r for r in asia_rows if (r.get("id") or r.get("paper_id")) in want_asia]
                if len(sub_asia) != len(want_asia):
                    missing_asia = sorted(want_asia - {(r.get("id") or r.get("paper_id")) for r in sub_asia})
                    raise ValueError(f"Unknown/wrong-split repair IDs in asia: {missing_asia[:5]}")
                matched_total += len(sub_asia)
                if sub_asia:
                    jobs.append(("asia", "asia84", sub_asia, len(asia_rows)))
            if matched_total != len(seen_rep):
                raise ValueError(f"Repair manifest count mismatch: matched {matched_total} != {len(seen_rep)}")
            return jobs
        jobs = [("scier", name, scier_rows[name], len(scier_rows[name])) for name in FULL_SCIER_SPLITS]
        if RUN_ASIA:
            jobs.append(("asia", "asia84", asia_rows, len(asia_rows)))
        return jobs


    if RUN_MODE != "dry_run":
        jobs = select_jobs()
        signature_config = {
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "packages": PINS,
            "quantization": loaded_model["quantization"], "compute_dtype": loaded_model["compute_dtype"],
            "attention": ATTENTION_BACKEND, "torch": loaded_model["torch"], "seed": 42,
            "input_manifest_sha256": file_digest(INPUT_ROOT / "manifest.json"),
            "code_sha256": NOTEBOOK_CODE_SHA256,
            "prompt_sha256": json_digest(
                [SCIER_PROMPT, ASIA_PROMPT, SCIER_REPAIR_HINT, ASIA_REPAIR_HINT]
                if RUN_MODE == "repair"
                else [SCIER_PROMPT, ASIA_PROMPT]
            ),
            "batch_items": EFFECTIVE_BATCH, "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_new_tokens": EFFECTIVE_NEW_TOKENS,
            "repair_mode": (RUN_MODE == "repair"),
        }
        checkpoint_path = RUN_DIR / "checkpoint.json"
        if RUN_MODE == "repair":
            try:
                state = open_checkpoint(checkpoint_path, signature_config, RESUME_ZIP)
            except ValueError as exc:
                print(f"Cảnh báo RUN_MODE='repair': bỏ qua checkpoint/RESUME_ZIP lệch chữ ký ({exc}); khởi tạo repair checkpoint mới.")
                state = None
                if checkpoint_path.exists():
                    try:
                        state = open_checkpoint(checkpoint_path, signature_config, None)
                    except ValueError:
                        state = None
                if state is None:
                    state = {
                        "schema": CHECKPOINT_SCHEMA,
                        "signature": json_digest(signature_config),
                        "config": signature_config,
                        "records": {},
                    }
        else:
            state = open_checkpoint(checkpoint_path, signature_config, RESUME_ZIP)
        write_json_atomic(checkpoint_path, state)
        deadline = None if STOP_AFTER_MINUTES is None else time.monotonic() + 60 * STOP_AFTER_MINUTES
        try:
            for task, name, rows, total in jobs:
                print(f"{name}: chạy {len(rows)} / {total} mục (batch={EFFECTIVE_BATCH}, max_new_tokens={EFFECTIVE_NEW_TOKENS})")
                run_rows(rows, task, generate_qwen, state, checkpoint_path, EFFECTIVE_BATCH, EFFECTIVE_NEW_TOKENS, deadline, repair_mode=(RUN_MODE == "repair"))
        except KeyboardInterrupt:
            print("Đã ngắt lượt chạy. Chạy ô Xuất kết quả để đóng gói checkpoint.")
        finally:
            write_json_atomic(checkpoint_path, state)
    """, "inference")

    md("""
    ## Xuất kết quả

    Bảng dưới chỉ hiện F1 đầy đủ khi mọi dòng trong split gốc đã hoàn tất. Với pilot hoặc lượt chạy dở, JSON vẫn có phần chẩn đoán trên đúng số dòng đã hoàn tất và danh sách còn thiếu. Các cạnh xuất ra là ứng viên có trích đoạn kiểm được, để đối chiếu trước khi nhập vào đồ thị.
    """)
    code("""
    def export_kaggle_results():
        import csv

        names = ["checkpoint.json"]
        summary = []
        evaluations = {"scier": {}, "asia": {}}
        edge_rows = []
        selected_cohorts = {}
        for task, name, rows, total in jobs:
            predictions = predictions_for(rows, task, state)
            selected_cohorts[name] = [row["id"] for row in rows]
            metrics = score_scier(rows, predictions) if task == "scier" else score_asia(rows, predictions)
            is_entire_split = len(rows) == total
            report_ready = is_entire_split and metrics["coverage"]["complete"]
            metrics.update(
                entire_dataset_split=is_entire_split, official_full_split_report_ready=report_ready,
                full_split_score_ready=report_ready, dataset_total=total, run_mode=RUN_MODE,
            )
            metrics["runtime_statuses"] = dict(Counter(row["status"] for row in export_rows(rows, task, state)))
            evaluations[task][name] = metrics
            prediction_filename = f"predictions_{name}.jsonl"
            write_jsonl(RUN_DIR / prediction_filename, export_rows(rows, task, state))
            names.append(prediction_filename)

            if task == "scier":
                scores = metrics["strict"]["by_label"]
                diagnostics = metrics["completed_only"]["by_label"]
            else:
                scores = {"EVALUATED_ON": metrics["strict"]}
                diagnostics = {"EVALUATED_ON": metrics["completed_only"]}
                for row in rows:
                    for evidence in predictions.get(row["id"], []):
                        edge_rows.append({
                            "source": f'paper:{row["paper_id"]}', "relation": "EVALUATED_ON",
                            "target_type": "Dataset", "target_name": evidence["dataset"],
                            "paper_id": row["paper_id"], "url": row["url"], "year": row["year"],
                            "field": evidence["field"], "quote": evidence["quote"],
                            "start": evidence["start"], "end": evidence["end"],
                            "source_text_sha256": row["text_sha256"],
                            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                            "status": "candidate_requires_evaluation",
                        })

            for label, result in scores.items():
                summary.append({
                    "split": name, "label": label, "selected": len(rows), "dataset_total": total,
                    "completed": len(predictions), "coverage_of_selected": metrics["coverage"]["fraction"],
                    "precision_full": result["precision"] if report_ready else None,
                    "recall_full": result["recall"] if report_ready else None,
                    "f1_full": result["f1"] if report_ready else None,
                    "tp_completed": diagnostics[label]["tp"], "fp_completed": diagnostics[label]["fp"],
                    "fn_completed": diagnostics[label]["fn"], "f1_completed": diagnostics[label]["f1"],
                })

        for task, result in evaluations.items():
            filename = f"evaluation_{task}.json"
            write_json_atomic(RUN_DIR / filename, result)
            names.append(filename)
        write_jsonl(RUN_DIR / "candidate_asia_edges.jsonl", edge_rows)
        names.append("candidate_asia_edges.jsonl")
        with (RUN_DIR / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            summary_fields = list(summary[0]) if summary else [
                "split", "label", "selected", "dataset_total", "completed",
                "coverage_of_selected", "precision_full", "recall_full", "f1_full",
                "tp_completed", "fp_completed", "fn_completed", "f1_completed",
            ]
            writer = csv.DictWriter(file, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary)
        names.append("summary.csv")

        for filename in ("scier_v7_metrics.json", "asia_v5_metrics.json"):
            source = INPUT_ROOT / "baseline" / filename
            if source.is_file():
                shutil.copyfile(source, RUN_DIR / filename)
                names.append(filename)
        write_json_atomic(RUN_DIR / "run_manifest.json", {
            "schema": "btl-qwen35-results-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": RUN_MODE, "model": loaded_model, "config": signature_config,
            "checkpoint_signature": state["signature"], "selected_ids": selected_cohorts,
            "outputs": {name: file_digest(RUN_DIR / name) for name in names},
        })
        names.append("run_manifest.json")
        archive_name = f"btl_qwen35_{REPAIR_TAG}_results.zip" if RUN_MODE == "repair" else "btl_qwen35_results.zip"
        archive = WORK_ROOT / archive_name
        temporary = archive.with_suffix(".zip.tmp")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as file:
            for name in names:
                file.write(RUN_DIR / name, name)
        temporary.replace(archive)
        print("Tải tệp từ Output của Kaggle:", archive)

        def percent(value):
            return "—" if value is None else f"{100 * value:.2f}%"

        table = ["| Split | Quan hệ | Đã chạy / chọn / toàn tập | P · R · F1 đầy đủ | F1 trên phần đã chạy |",
                 "| --- | --- | ---: | ---: | ---: |"]
        for row in summary:
            coverage = f'{row["completed"]}/{row["selected"]}/{row["dataset_total"]}'
            full = " · ".join(percent(row[k]) for k in ("precision_full", "recall_full", "f1_full"))
            table.append(f'| {row["split"]} | {row["label"]} | {coverage} | {full} | {percent(row["f1_completed"])} |')
        display(Markdown(chr(10).join(table)))


    if RUN_MODE != "dry_run":
        export_kaggle_results()
    """, "export")

    md("""
    **Chạy tiếp ở một phiên Kaggle mới.** Tải ZIP kết quả, tạo một Dataset riêng tư chứa ZIP đó, gắn Dataset vào notebook và đặt `RESUME_ZIP` thành đường dẫn ZIP. Giữ phiên bản model, batch, đầu vào và tham số suy luận. Có thể đổi `RUN_MODE` từ pilot sang full. Các dòng hợp lệ có cùng cấu hình sẽ được dùng lại.
    """)

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output = HERE / target_filename
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output.name)


if __name__ == "__main__":
    build(standalone_repair=False)
    build(standalone_repair=True)
    build(
        standalone_repair=True,
        output_name="BTL_Qwen35_Repair_Round2_v26.ipynb",
        repair_tag="v26-repair",
        preferred_manifest_name="rejected_323_manifest.jsonl",
        expected_summary_text="323 ID còn lại sau vòng 1 (`241 scier_test + 63 scier_test_ood + 19 asia84`)",
    )
