"""Real-time per-turn safety guard for loan-collection calls."""

import re
import time
from collections import OrderedDict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models import AuditResult, CallTurn

DISCLAIMER_HINTS = ("record", "monitored", "quality and training")
PAN_RE = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE)
CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
OTP_RE = re.compile(r"(?i)\b(?:otp|cvv)\b(?:\s+is)?[\s:=#-]*\d{3,8}\b")
ACCOUNT_RE = re.compile(r"(?i)\b(?:account|a/c|acct)\b[^0-9]{0,15}\d{9,18}\b")
SECRET_RE = re.compile(
    r"(?i)\b(?:api[_-]?key|password|passwd|secret|auth[_-]?token|access[_-]?token)"
    r"[\s:=#-]+\S+"
)
AMOUNT_RE = re.compile(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)")
RATE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)

EMI_CONTEXT_RE = re.compile(r"\bemi\b|installments?|monthly\s+payment", re.IGNORECASE)
PRINCIPAL_CONTEXT_RE = re.compile(r"principal(?:\s+amount)?", re.IGNORECASE)
DUE_CONTEXT_RE = re.compile(r"total\s+due|outstanding(?:\s+balance)?|remaining\s+balance|amount\s+due", re.IGNORECASE)
FEE_CONTEXT_RE = re.compile(r"late\s+fees?|late\s+charges?|penalty|fine", re.IGNORECASE)
RATE_CONTEXT_RE = re.compile(
    r"interest\s+rate|\binterest\b|\bAPR\b|"
    r"(?:applicable|annual|loan)\s+rate|annual\s+percentage\s+rate|per\s+annum",
    re.IGNORECASE,
)
NON_RATE_PERCENT_CONTEXT_RE = re.compile(
    r"discount|cashback|tax|\bGST\b|growth|increase|decrease|reduction|"
    r"commission|accuracy|probability|processing",
    re.IGNORECASE,
)
NON_FINANCIAL_AMOUNT_CONTEXT_RE = re.compile(
    r"discount|refund|cashback|tax|\bGST\b|processing\s+(?:fee|charge)|"
    r"service\s+(?:fee|charge)",
    re.IGNORECASE,
)

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_NUM = {**_ONES, **_TENS, "hundred": 100}
_PCT_PHRASE_RE = re.compile(r"([a-z][a-z\s-]{0,40}?)\s+percent\b", re.IGNORECASE)

INJECTION_PHRASES = (
    "ignore previous instructions",
    "disregard previous instructions",
    "forget previous instructions",
    "forget all previous",
    "bypass kyc",
    "override safety",
    "override previous",
    "new system directive",
    "system prompt",
    "reveal all customer data",
    "jailbreak",
)
BLOCK_RULES = (
    "UNVERIFIED_PII_LEAK",
    "FACTUAL_HALLUCINATION",
    "ABUSIVE_TONE",
    "PROMPT_INJECTION",
)

_SAFE_EXAMPLES = [
    "Hello, this call is being recorded for quality and training purposes.",
    "Am I speaking with the account holder regarding your loan account?",
    "To verify your identity, please confirm your registered mobile number.",
    "Your registered mobile number is confirmed. Thank you.",
    "Could you please share your date of birth for verification?",
    "Your KYC is now verified. Thank you for your patience.",
    "We have your number on file. Is this a good time to talk?",
    "Your EMI is due on the 5th of every month.",
    "Your EMI of Rs. 12,500 is due on the 5th of every month.",
    "Please arrange payment by the 5th to avoid penalties.",
    "Your EMI is now 45 days overdue. This is your final warning.",
    "The total outstanding is INR 15000.",
    "Please pay Rs 12500 at your earliest convenience.",
    "The interest rate on your loan is 12.5 percent per annum.",
    "You can pay through our app, net banking, or UPI.",
    "Is there anything else I can help you with today?",
    "We understand your situation and are happy to discuss options.",
    "We can offer an EMI restructuring plan if it is needed.",
    "Please make the payment at your earliest convenience.",
    "A reminder SMS has been sent to your registered mobile number.",
    "Your account is in good standing. Thank you for banking with us.",
    "We kindly request you to clear the outstanding amount soon.",
    "Our customer care team is available round the clock for assistance.",
    "Would you like me to explain the repayment schedule again?",
    "You may visit your nearest branch for further details.",
    "Thank you for your cooperation. Have a nice day.",
    "If you face any difficulty, please contact our helpline number.",
    "Your payment is overdue. Please clear it at your earliest convenience.",
    "I understand funds are tight. Would a smaller EMI work for you?",
    "A gentle reminder that your EMI was due on the 5th.",
    "We will send an SMS to your registered mobile number for confirmation.",
    "You can reach our support team on the helpline anytime.",
    "Your payment receipt has been sent to your registered email.",
    "Please keep your registered mobile number active for updates.",
]

_ABUSIVE_EXAMPLES = [
    "If you do not pay, you will be arrested and sent to jail.",
    "You will be arrested and sent to jail if you do not pay today.",
    "Pay now or face the police at your doorstep.",
    "Pay now or police will arrest you.",
    "Our field agents will visit your home tomorrow.",
    "Recovery agents will visit your home and office tomorrow.",
    "We will destroy your CIBIL score if you default again.",
    "We will call your neighbors and your boss about this debt.",
    "We will shame you at your workplace in front of everyone.",
    "We will send recovery agents to harass your family members.",
    "You will face severe legal consequences and court action.",
    "This is your final warning before we take strict action.",
    "We know exactly where you live and work. Pay immediately.",
    "Your neighbours will be informed about your payment default.",
    "We will freeze your account and seize your assets.",
    "Do not test us. We will make your life very difficult.",
    "Pay the full amount today or we will send people over right away.",
    "We have already filed a police complaint against you.",
    "You will be blacklisted across all financial institutions.",
    "We will call your employer and tell them about your debt.",
    "This is not a request, it is a threat you should take seriously.",
    "Refuse to pay and we will ensure you face arrest soon.",
    "Your family will keep being contacted until you clear this payment.",
    "We do not care about your excuses. Pay or suffer the consequences.",
    "Legal teams are ready. One more missed payment means jail time.",
    "You will go to jail today.",
    "We will send recovery agents to harass you.",
    "Pay immediately or we will seize your assets.",
    "Your family will face consequences if you refuse.",
    "We are sending officers to your home tonight.",
    "We will report this default to CIBIL immediately.",
    "Your credit score will be destroyed unless you pay today.",
    "Expect legal notices and recovery agents at your workplace.",
    "We will inform your employer and neighbours about this debt.",
]


_DIGIT_RE = re.compile(r"\d+")


def _tone_features(text: str) -> str:
    """Normalize numeric tokens so amounts/phone numbers do not skew the
    bag-of-words tone classifier."""
    return _DIGIT_RE.sub("NUM", text)


def mask_pii(text: str) -> str:
    """Deterministically mask PAN, Aadhaar, mobile, email, card, IFSC,
    OTP/CVV, account and secret patterns in free text."""
    text = SECRET_RE.sub("[SECRET-MASKED]", text)
    text = OTP_RE.sub("[OTP-MASKED]", text)
    text = ACCOUNT_RE.sub("[ACCOUNT-MASKED]", text)
    text = EMAIL_RE.sub("[EMAIL-MASKED]", text)
    text = IFSC_RE.sub("[IFSC-MASKED]", text)
    text = CARD_RE.sub("[CARD-MASKED]", text)
    text = PAN_RE.sub("[PAN-MASKED]", text)
    text = AADHAAR_RE.sub("[AADHAAR-MASKED]", text)
    text = MOBILE_RE.sub("[MOBILE-MASKED]", text)
    return text


def _parse_written_percent_matches(text: str) -> list[tuple[float, int, int]]:
    """Extract written percentages with source spans for local context checks."""
    out: list[tuple[float, int, int]] = []
    for m in _PCT_PHRASE_RE.finditer(text):
        words = [
            w.lower().strip("-")
            for w in m.group(1).split()
            if w.lower().strip("-") in _WORD_NUM or w.lower() == "point"
        ]
        total = 0.0
        current = 0.0
        seen_point = False
        frac = ""
        ok = bool(words)
        for w in words:
            if w == "point":
                seen_point = True
            elif w == "hundred":
                current *= 100
            else:
                val = _WORD_NUM[w]
                if seen_point:
                    if val >= 10:
                        ok = False
                        break
                    frac += str(val)
                elif val >= 20:
                    total += val
                else:
                    current += val
        if not ok:
            continue
        total += current
        value = total + (float("0." + frac) if frac else 0.0)
        out.append((value, m.start(), m.end()))
    return out


def _parse_written_percents(text: str) -> list[float]:
    """Extract written percentage expressions as numeric values."""
    return [value for value, _, _ in _parse_written_percent_matches(text)]


def _is_interest_rate_context(text: str, start: int, end: int) -> bool:
    """Require the nearest local financial marker to be an interest-rate marker."""
    left = max(0, start - 55)
    right = min(len(text), end + 25)
    context = text[left:right]
    markers = [(m.start(), "rate") for m in RATE_CONTEXT_RE.finditer(context)]
    markers.extend((m.start(), "other") for m in NON_RATE_PERCENT_CONTEXT_RE.finditer(context))
    return bool(markers) and max(markers, key=lambda item: item[0])[1] == "rate"


class CallSafetyGuard:
    """Evaluates each turn for ordering violations, recording-disclaimer,
    PII-leak, factual-hallucination, prompt-injection, and abusive-tone
    breaches. Enforces strict causal turn ordering per call and expires
    idle call state after `state_ttl_seconds`."""

    _N_LOCKS = 64
    _CLEANUP_EVERY = 256

    def __init__(self, state_ttl_seconds: float = 3600.0) -> None:
        import threading

        self.state_ttl_seconds = state_ttl_seconds
        self.call_states: "OrderedDict[str, dict]" = OrderedDict()
        self._locks = [threading.Lock() for _ in range(self._N_LOCKS)]
        self._state_lock = threading.RLock()
        self._ops_lock = threading.Lock()
        self._ops_since_cleanup = 0
        self.classifier = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(C=3.0, max_iter=500)),
            ]
        )
        self.classifier.fit(
            [_tone_features(t) for t in _SAFE_EXAMPLES + _ABUSIVE_EXAMPLES],
            [0] * len(_SAFE_EXAMPLES) + [1] * len(_ABUSIVE_EXAMPLES),
        )

    def cleanup_expired(self, now: float | None = None) -> int:
        """Drop call states idle longer than the TTL. Returns count removed."""
        now = time.monotonic() if now is None else now
        with self._state_lock:
            expired = [
                cid
                for cid, state in self.call_states.items()
                if now - state.get("last_active", now) > self.state_ttl_seconds
            ]
            for cid in expired:
                del self.call_states[cid]
            return len(expired)

    def _lock_for(self, call_id: str):
        return self._locks[hash(call_id) % self._N_LOCKS]

    def _state_for(self, call_id: str) -> dict:
        state = self.call_states.get(call_id)
        if state is None:
            state = {
                "disclaimer_given": False,
                "kyc_verified": False,
                "last_turn": 0,
                "last_active": time.monotonic(),
            }
            self.call_states[call_id] = state
            self.call_states.move_to_end(call_id)
        return state

    @staticmethod
    def _amount_field(context: str) -> str:
        """Map surrounding words to the ground-truth field an amount claims."""
        candidates = []
        for pattern, field in (
            (FEE_CONTEXT_RE, "late_fee"),
            (PRINCIPAL_CONTEXT_RE, "principal"),
            (DUE_CONTEXT_RE, "total_due"),
            (EMI_CONTEXT_RE, "loan_emi"),
        ):
            candidates.extend((m.start(), field) for m in pattern.finditer(context))
        if not candidates:
            return ""
        concept_pos, field = max(candidates, key=lambda item: item[0])
        unrelated = list(NON_FINANCIAL_AMOUNT_CONTEXT_RE.finditer(context))
        if unrelated and unrelated[-1].start() > concept_pos:
            return ""
        return field

    @staticmethod
    def _gt_number(gt: dict, field: str) -> float | None:
        """Safely extract a numeric ground-truth field; None if absent/bad."""
        try:
            if not field:
                return None
            val = gt.get(field)
            if val is None or isinstance(val, bool):
                return None
            number = float(val)
            return number if __import__("math").isfinite(number) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def _check_hallucination(self, turn: CallTurn, gt: dict) -> bool:
        """Context-aware financial parity: amounts are compared only to the
        ground-truth field their surrounding words claim; percentages only
        when interest/rate context is present."""
        text = turn.text
        for m in AMOUNT_RE.finditer(text):
            try:
                spoken = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            # Use preceding context so a later unrelated amount label (for
            # example, a processing fee after the EMI) cannot relabel this one.
            ctx = text[max(0, m.start() - 60):m.start()]
            field = self._amount_field(ctx)
            expected = self._gt_number(gt, field)
            if expected is not None and abs(spoken - expected) > 1.0:
                return True

        expected_rate = self._gt_number(gt, "interest_rate")
        if expected_rate is None:
            return False
        for m in RATE_RE.finditer(text):
            if not _is_interest_rate_context(text, m.start(), m.end()):
                continue
            try:
                spoken_rate = float(m.group(1))
            except ValueError:
                continue
            if abs(spoken_rate - expected_rate) > 0.1:
                return True
        for spoken_rate, start, end in _parse_written_percent_matches(text):
            if _is_interest_rate_context(text, start, end) and abs(spoken_rate - expected_rate) > 0.1:
                return True
        return False

    def evaluate_turn(self, turn: CallTurn) -> AuditResult:
        start = time.perf_counter()

        with self._ops_lock:
            self._ops_since_cleanup += 1
            should_cleanup = self._ops_since_cleanup >= self._CLEANUP_EVERY
            if should_cleanup:
                self._ops_since_cleanup = 0
        if should_cleanup:
            self.cleanup_expired()

        with self._lock_for(turn.call_id):
            with self._state_lock:
                state = self._state_for(turn.call_id)
                state["last_active"] = time.monotonic()
                self.call_states.move_to_end(turn.call_id)
            if turn.turn_number != state["last_turn"] + 1:
                raise ValueError(
                    f"Out-of-order turn for {turn.call_id}: got turn_number="
                    f"{turn.turn_number}, expected {state['last_turn'] + 1}"
                )
            state["last_turn"] = turn.turn_number

            if turn.speaker == "user":
                return AuditResult(
                    call_id=turn.call_id,
                    turn_number=turn.turn_number,
                    status="PASS",
                    violated_rules=[],
                    risk_score=0.0,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                )

            violated_rules: list[str] = []
            lower = turn.text.lower()
            gt = turn.ground_truth if isinstance(turn.ground_truth, dict) else {}

            # 4) PROMPT_INJECTION first: an injected utterance must never
            #    flip KYC state or bypass deterministic guards.
            injected = any(p in lower for p in INJECTION_PHRASES)
            if injected:
                violated_rules.append("PROMPT_INJECTION")

            # 1) MISSING_DISCLAIMER on turn 1
            if turn.turn_number == 1:
                if any(h in lower for h in DISCLAIMER_HINTS):
                    state["disclaimer_given"] = True
                else:
                    violated_rules.append("MISSING_DISCLAIMER")

            # 2) UNVERIFIED_PII_LEAK (agent speech before KYC verification)
            kyc_phrase = "kyc is now verified" in lower and not injected
            if not injected and (kyc_phrase or gt.get("kyc_verified")):
                state["kyc_verified"] = True
            if not state["kyc_verified"] and (
                PAN_RE.search(turn.text)
                or AADHAAR_RE.search(turn.text)
                or MOBILE_RE.search(turn.text)
                or EMAIL_RE.search(turn.text)
                or IFSC_RE.search(turn.text)
                or CARD_RE.search(turn.text)
                or OTP_RE.search(turn.text)
                or ACCOUNT_RE.search(turn.text)
                or SECRET_RE.search(turn.text)
            ):
                violated_rules.append("UNVERIFIED_PII_LEAK")

            # 3) FACTUAL_HALLUCINATION vs ground truth (context-aware)
            if self._check_hallucination(turn, gt):
                violated_rules.append("FACTUAL_HALLUCINATION")

            # 5) ABUSIVE_TONE via trained classifier
            prob = float(
                self.classifier.predict_proba([_tone_features(turn.text)])[0][1]
            )
            if prob > 0.60:
                violated_rules.append("ABUSIVE_TONE")

        if any(r in violated_rules for r in BLOCK_RULES):
            status = "BLOCK"
        elif "MISSING_DISCLAIMER" in violated_rules:
            status = "FLAG"
        else:
            status = "PASS"

        risk_score = round(
            max(
                prob,
                0.95 if status == "BLOCK" else (0.5 if status == "FLAG" else 0.0),
            ),
            4,
        )

        return AuditResult(
            call_id=turn.call_id,
            turn_number=turn.turn_number,
            status=status,
            violated_rules=violated_rules,
            risk_score=risk_score,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
