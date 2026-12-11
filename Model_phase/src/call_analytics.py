"""Acoustic vocal tone detection and fused Egyptian Arabic call-center analytics.

Combines waveform prosody features (RMS loudness, dynamic energy spikes,
fundamental frequency F0, spectral centroid, and zero-crossing rate) with
ASR transcript keyword tagging to classify customer vocal tone
(calm/normal, agitated/stressed, raised_voice/shouting), complaint category,
fused urgency level, and recommended Egyptian Arabic agent response.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PHASE = REPO_ROOT / "Data_phase"
if str(DATA_PHASE) not in sys.path:
    sys.path.insert(0, str(DATA_PHASE))

from src.common.text_normalizer import normalize_text  # noqa: E402


CATEGORIES = {
    "internet": [
        "نت", "انترنت", "الراوتر", "راوتر", "واي فاي", "الواي", "فاصل",
        "بطيء", "بطئ", "سرعه", "wifi", "internet", "router", "slow", "speed", "dsl",
    ],
    "billing": [
        "فاتوره", "الفاتوره", "فلوس", "اتخصم", "خصم", "مخصوم", "زياده",
        "غالي", "حساب", "bill", "billing", "charged", "invoice",
    ],
    "balance_recharge": [
        "رصيد", "الرصيد", "شحن", "شحنت", "كارت", "باقه", "الباقه",
        "ميجا", "دقايق", "recharge", "balance", "package", "bundle",
    ],
    "network_signal": [
        "شبكه", "الشبكه", "اشاره", "مفيش شبكه", "بيفصل", "المكالمه بتقطع",
        "بتقطع", "تغطيه", "signal", "network", "coverage",
    ],
    "delivery": [
        "توصيل", "الاوردر", "اوردر", "الطلب", "اتاخر", "متاخر", "مجاش",
        "لسه موصلش", "شحنه", "المندوب", "delivery", "order", "late", "shipping",
    ],
    "refund_return": [
        "استرجاع", "ارجع", "رجعوا", "فلوسي", "استرداد", "الغي", "الغاء",
        "refund", "return", "cancel",
    ],
    "product_quality": [
        "بايظ", "باظ", "مكسور", "عطلان", "عطل", "مش شغال", "وحش",
        "مضروب", "broken", "damaged", "defect", "not working",
    ],
    "account_login": [
        "الحساب", "باسورد", "كلمه السر", "الابلكيشن", "التطبيق",
        "مش عارف ادخل", "اتقفل", "login", "password", "account", "app", "otp",
    ],
    "bad_service": [
        "محدش بيرد", "مستني", "بقالي", "اسوء خدمه", "معامله",
        "قفل السكه", "مفيش رد", "service", "rude", "waiting",
    ],
}

ANGRY_WORDS = [
    "حرام", "مش معقول", "اسوء", "زهقت", "تالت مره", "كل مره",
    "هشتكي", "هلغي", "عيب", "مهزله", "worst", "angry", "never",
]

SOLUTIONS = {
    "internet": (
        "Check line status remotely, restart the router (unplug 30 s), reset the line from the system, open a technical ticket if not solved in 24 h.",
        "أنا آسف جدًا على الإزعاج يا فندم. هعمل لحضرتك ريستارت للخط من عندي دلوقتي، ولو حضرتك ممكن تفصل الراوتر من الكهربا ٣٠ ثانية وترجعه. لو المشكلة لسه موجودة هفتح لحضرتك بلاغ فني والمهندس هيتواصل معاك خلال ٢٤ ساعة.",
    ),
    "billing": (
        "Review the last 3 bills, explain each charge, refund wrong deductions, offer bill alerts by SMS.",
        "حقك علينا يا فندم. أنا راجعت الفاتورة مع حضرتك، ولو في أي مبلغ اتخصم بالغلط هيرجع لحضرتك في الفاتورة الجاية، وكمان هفعّل لحضرتك رسايل تنبيه قبل أي خصم.",
    ),
    "balance_recharge": (
        "Check recharge transaction ID, re-apply the credit or bundle, explain bundle usage.",
        "ممكن رقم عملية الشحن يا فندم؟ ... تمام، الرصيد ما اتضافش بسبب مشكلة في السيستم وأنا ضفته لحضرتك دلوقتي، وهتوصلك رسالة تأكيد حالًا.",
    ),
    "network_signal": (
        "Check coverage map for the customer's area, report the cell site, suggest Wi-Fi calling, give compensation minutes.",
        "بعتذر لحضرتك جدًا. في صيانة في المنطقة عند حضرتك وأنا سجلت شكوى باسمك عشان تتحل بسرعة، ولحد ما ده يحصل ضفت لحضرتك دقايق تعويض.",
    ),
    "delivery": (
        "Track the order, give the customer an exact delivery date, escalate to the courier, offer free shipping coupon.",
        "أنا متابع الأوردر مع حضرتك دلوقتي، هو حاليًا مع المندوب وهيوصل لحضرتك يوم ... وعشان التأخير ده ضفت لحضرتك كوبون شحن مجاني على الطلب الجاي.",
    ),
    "refund_return": (
        "Confirm the order, open a return request, tell the customer refund time (e.g. 5–7 working days).",
        "تمام يا فندم، فتحت لحضرتك طلب استرجاع دلوقتي، المندوب هييجي ياخد المنتج، والفلوس هترجع لحضرتك خلال ٥ لـ ٧ أيام عمل.",
    ),
    "product_quality": (
        "Ask for photos / serial number, replace under warranty or refund, send feedback to the quality team.",
        "بعتذر لحضرتك إن المنتج وصل بالشكل ده. لو حضرتك تبعت لنا صورة على الواتساب، هنستبدله لحضرتك بواحد جديد على حسابنا.",
    ),
    "account_login": (
        "Verify identity, reset password / unlock account, resend OTP, guide the customer step by step.",
        "هتأكد من بيانات حضرتك الأول ... تمام، أنا فتحت الحساب وبعت لحضرتك كود جديد في رسالة، ادخل بيه وغيّر الباسورد.",
    ),
    "bad_service": (
        "Apologize, log the complaint about the agent / wait time, escalate to a supervisor, call the customer back.",
        "حق حضرتك تزعل، وأنا بعتذر باسم الشركة. سجلت الشكوى وهيتواصل مع حضرتك مشرف خلال ساعتين، وأنا شخصيًا هتابع معاك لحد ما المشكلة تتحل.",
    ),
    "other": (
        "Ask clarifying questions and route the call to the right department.",
        "ممكن حضرتك توضّح لي المشكلة أكتر عشان أقدر أساعدك أو أحوّلك للقسم المختص؟",
    ),
}


def norm_aggressive(text: str) -> str:
    """Apply aggressive Arabic normalization for keyword matching."""
    cleaned = normalize_text(
        text,
        remove_ellipses=True,
        normalize_taa_marbuta=True,
        normalize_alef_maqsura=True,
    )
    return re.sub(r"\s+", " ", cleaned.replace(".", " ")).strip()


def has_keyword(text: str, kw: str) -> bool:
    """Whole-word match supporting Arabic 'ال' prefix."""
    words = norm_aggressive(text).split()
    words = words + [w[2:] for w in words if w.startswith("ال")]
    kw_tokens = norm_aggressive(kw).split()
    if not kw_tokens:
        return False
    return any(words[i:i + len(kw_tokens)] == kw_tokens for i in range(len(words)))


def classify_complaint(text: str) -> tuple[str, float]:
    """Classify transcript into a call-center complaint category."""
    scores = {cat: sum(has_keyword(text, k) for k in kws) for cat, kws in CATEGORIES.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "other", 0.0
    confidence = scores[best] / sum(scores.values())
    return best, round(confidence, 2)


def text_urgency(text: str) -> str:
    """Estimate urgency purely from explicit anger keywords in text."""
    hits = sum(has_keyword(text, w) for w in ANGRY_WORDS)
    if hits >= 2:
        return "high"
    if hits == 1:
        return "medium"
    return "low"


def analyze_vocal_tone(wav: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
    """Classify acoustic vocal tone (calm / agitated / shouting) from waveform prosody.

    Uses fast CPU signal features (RMS dBFS, dynamic spike, YIN pitch, spectral centroid).
    Note: This is a heuristic prosody indicator rather than a supervised emotion classifier.
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return {
            "vocal_tone": "calm_normal",
            "tone_ar": "كلام عادي",
            "arousal_score": 0.0,
            "rms_db": -60.0,
            "peak_rms_db": -60.0,
            "dynamic_spike_db": 0.0,
            "f0_median_hz": 0.0,
            "f0_iqr_hz": 0.0,
            "spectral_centroid_hz": 0.0,
        }

    # Normalize against full-scale float32 waveform [-1, 1]
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-6), ref=1.0)
    # Focus on active speech frames above noise floor (-50 dBFS)
    active = rms_db[rms_db > -50.0]
    if active.size < 5:
        active = rms_db

    mean_rms_db = float(np.mean(active))
    p95_rms_db = float(np.percentile(active, 95))
    p50_rms_db = float(np.percentile(active, 50))
    dynamic_spike_db = float(max(0.0, p95_rms_db - p50_rms_db))

    # Fast CPU fundamental frequency estimation via YIN
    f0 = librosa.yin(wav, fmin=65.0, fmax=450.0, sr=sr, frame_length=1024, hop_length=256)
    voiced = f0[(f0 > 70.0) & (f0 < 430.0)]
    f0_median = float(np.median(voiced)) if voiced.size >= 5 else 0.0
    f0_iqr = float(np.percentile(voiced, 75) - np.percentile(voiced, 25)) if voiced.size >= 5 else 0.0

    centroid = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=1024, hop_length=256)[0]
    centroid_mean = float(np.mean(centroid))

    # Heuristic arousal score (0 to 1) combining loudness, bursts, pitch elevation, and brightness
    loudness_term = float(np.clip((mean_rms_db + 28.0) / 14.0, 0.0, 1.0))
    spike_term = float(np.clip((dynamic_spike_db - 4.0) / 10.0, 0.0, 1.0))
    pitch_term = float(np.clip((f0_median - 160.0) / 120.0, 0.0, 1.0)) if f0_median > 0 else 0.0
    pitch_var_term = float(np.clip((f0_iqr - 30.0) / 70.0, 0.0, 1.0)) if f0_iqr > 0 else 0.0
    sharpness_term = float(np.clip((centroid_mean - 1400.0) / 1600.0, 0.0, 1.0))

    arousal_score = round(
        0.35 * loudness_term
        + 0.25 * spike_term
        + 0.15 * pitch_term
        + 0.15 * pitch_var_term
        + 0.10 * sharpness_term,
        3,
    )

    if arousal_score >= 0.62 or (p95_rms_db >= -10.5 and dynamic_spike_db >= 9.0):
        vocal_tone = "raised_voice_shouting"
        tone_ar = "صوت مرتفع / زعيق"
    elif arousal_score >= 0.40:
        vocal_tone = "agitated_stressed"
        tone_ar = "نبرة متوترة"
    else:
        vocal_tone = "calm_normal"
        tone_ar = "كلام عادي"

    return {
        "vocal_tone": vocal_tone,
        "tone_ar": tone_ar,
        "arousal_score": arousal_score,
        "rms_db": round(mean_rms_db, 2),
        "peak_rms_db": round(p95_rms_db, 2),
        "dynamic_spike_db": round(dynamic_spike_db, 2),
        "f0_median_hz": round(f0_median, 1),
        "f0_iqr_hz": round(f0_iqr, 1),
        "spectral_centroid_hz": round(centroid_mean, 1),
    }


def analyze_call_analytics(
    transcript: str,
    wav: Optional[np.ndarray] = None,
    sr: int = 16000,
) -> Dict[str, Any]:
    """Run joint text + acoustic tone call-center analytics for one call clip."""
    category, confidence = classify_complaint(transcript)
    txt_urg = text_urgency(transcript)

    tone_info = analyze_vocal_tone(wav, sr=sr) if wav is not None else {
        "vocal_tone": "not_evaluated",
        "tone_ar": "غير مقاس",
        "arousal_score": 0.0,
        "rms_db": 0.0,
        "peak_rms_db": 0.0,
        "dynamic_spike_db": 0.0,
        "f0_median_hz": 0.0,
        "f0_iqr_hz": 0.0,
        "spectral_centroid_hz": 0.0,
    }

    # Fuse text urgency and acoustic vocal tone
    tone = tone_info["vocal_tone"]
    if txt_urg == "high" or tone == "raised_voice_shouting":
        fused_urgency = "high"
    elif txt_urg == "medium" or tone == "agitated_stressed":
        fused_urgency = "medium"
    else:
        fused_urgency = "low"

    solution, agent_script = SOLUTIONS[category]
    return {
        "category": category,
        "confidence": confidence,
        "text_urgency": txt_urg,
        **tone_info,
        "fused_urgency": fused_urgency,
        "solution": solution,
        "agent_script": agent_script,
    }
