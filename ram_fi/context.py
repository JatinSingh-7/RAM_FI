"""Independent provenance, approved source alignment and BA-TFD+ interchange."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from .evidence import sha256
from .media import decode


def provenance(path: Path):
    result = dict(
        status="UNAVAILABLE", validator=None, manifest_present=None, details=[]
    )
    try:
        import c2pa

        result["validator"] = "c2pa-python " + version("c2pa-python")
        settings = c2pa.Settings.from_dict(
            {"verify": {"remote_manifest_fetch": False, "verify_after_reading": True}}
        )
        with c2pa.Context(settings) as ctx, c2pa.Reader(path, context=ctx) as reader:
            state = reader.get_validation_state()
            active = reader.get_active_manifest() or {}
            result.update(
                status={"Valid": "VALID", "Trusted": "VALID", "Invalid": "INVALID"}.get(
                    state, "UNREADABLE"
                ),
                manifest_present=True,
                validation_state=state,
                signer=active.get("signature_info"),
                trust="TRUSTED" if state == "Trusted" else "UNCONFIRMED",
                assertions=[a.get("label") for a in active.get("assertions", [])],
                details=reader.get_validation_results(),
            )
    except ImportError:
        pass
    except Exception as exc:
        kind = c2pa.C2paError
        if isinstance(exc, kind.ManifestNotFound):
            result.update(status="ABSENT", manifest_present=False)
        elif isinstance(exc, kind.NotSupported):
            result["status"] = "UNSUPPORTED"
        elif isinstance(exc, kind.Signature):
            result["status"] = "INVALID"
        else:
            result["status"] = "VALIDATION_ERROR"
        result["details"] = [type(exc).__name__]
    return result


def fingerprint(frames, audio):
    keys = {}
    if frames:
        im = Image.fromarray(frames[len(frames) // 2][1]).convert("L").resize((32, 32))
        low = dctn(np.asarray(im, dtype=float), norm="ortho")[:8, :8].flatten()[1:]
        if np.std(low) > 1:
            keys["image"] = np.where(low > np.median(low), 1.0, -1.0) / np.sqrt(
                len(low)
            )
    if audio is not None and len(audio) >= 1024 and np.std(audio) > 0.0001:
        chunks = audio[: len(audio) // 512 * 512].reshape(-1, 512)
        power = np.abs(np.fft.rfft(chunks * np.hanning(512), axis=1))[:, :256]
        bands = np.log1p(power.reshape(len(chunks), 32, 8).mean(2))
        signature = np.concatenate([v.mean(0) for v in np.array_split(bands, 2)])
        signature -= signature.mean()
        keys["audio"] = signature / max(1e-8, np.linalg.norm(signature))
    return keys


def align(query, original):
    """Fixed-speed lag search. Penalize low coverage and leave unmatched spans explicit."""
    best = None
    for lag in range(1 - len(query), len(original)):
        matches = []
        for i, (a, b, q) in enumerate(query):
            j = i + lag
            if not 0 <= j < len(original):
                continue
            x, y, r = original[j]
            scores = {
                k: float(np.clip(q[k] @ r[k], -1, 1))
                for k in sorted(q.keys() & r.keys())
            }
            if not scores:
                continue
            supported = [
                k for k, v in scores.items() if v >= dict(image=0.78, audio=0.965)[k]
            ]
            if supported:
                matches.append(
                    dict(
                        index=i,
                        start=a,
                        end=b,
                        source_start=x,
                        source_end=y,
                        similarity=scores,
                        divergent=sorted(set(scores) - set(supported)),
                    )
                )
        if len(matches) < min(2, len(query)):
            continue
        score = sum(max(m["similarity"].values()) for m in matches) / len(query)
        if best is None or score > best["score"]:
            covered = {m["index"] for m in matches}
            best = dict(
                score=score,
                coverage=len(covered) / len(query),
                aligned=matches,
                unmatched=[
                    [a, b] for i, (a, b, _) in enumerate(query) if i not in covered
                ],
            )
    return best


def references(registry, query, cfg):
    result = dict(
        status="UNAVAILABLE",
        matches=[],
        method="DCT hash and spectral cosine, fixed window lag",
    )
    if not registry:
        return result
    errors = []
    for row in json.loads(Path(registry).read_text(encoding="utf8")):
        if row.get("verified") is not True or row.get("tier") not in (1, 2):
            continue
        try:
            fields = (
                "id",
                "organization",
                "url",
                "license",
                "approved_by",
                "sha256",
                "subject",
            )
            if not all(row.get(k) for k in fields):
                raise ValueError("Incomplete approval")
            path = Path(registry).parent / row["path"]
            if sha256(path) != row["sha256"]:
                raise ValueError("Hash mismatch")
            meta, segments = decode(path, cfg)
            source = [(a, b, fingerprint(f, s)) for a, b, f, s, _ in segments]
            match = align(query, source)
            if match:
                match.update(
                    source={k: row.get(k) for k in (*fields, "date", "tier")},
                    source_truncated=meta["truncated"],
                )
                result["matches"].append(match)
        except (ValueError, OSError, KeyError) as e:
            errors.append(dict(id=row.get("id"), error=type(e).__name__))
    result["matches"].sort(key=lambda m: -m["score"])
    result.update(
        status="CANDIDATE" if result["matches"] else "NO_MATCH", errors=errors
    )
    return result


def temporal(path: Path, media: dict, directory: Path | None) -> dict:
    """Accept only hash-bound, officially postprocessed, constant-rate LAV-DF sidecars."""
    if not directory:
        return dict(
            status="UNAVAILABLE", reason="BA-TFD+ sidecar not configured", proposals=[]
        )
    try:
        digest = sha256(path)
        r = json.loads((Path(directory) / (digest + ".json")).read_text())
        if (
            r["sha256"] != digest
            or r["fps"] != 25
            or media["fps"] != 25
            or r["model"] != "batfd_plus_default"
            or not r["checkpoint_sha256"]
            or not media["audio_streams"]
            or media["truncated"]
            or r["cfr_verified"] is not True
        ):
            raise ValueError("Invalid BA-TFD+ mapping")
        proposals = []
        for score, start, end in r["proposals"]:
            if not (
                0 <= start < end <= 512
                and 0 <= score <= 1
                and end / 25 <= media["analyzed_seconds"] + 0.04
            ):
                raise ValueError("Invalid proposal")
            proposals.append(dict(start=start / 25, end=end / 25, score=score))
        return dict(
            status="OK", checkpoint_sha256=r["checkpoint_sha256"], proposals=proposals
        )
    except (ValueError, KeyError, TypeError, OSError) as e:
        return dict(status="UNAVAILABLE", reason=type(e).__name__, proposals=[])
