"""Bidirectional local PII redaction layer for Open Sales Brain."""
from __future__ import annotations

import copy
import re
import urllib.parse
from typing import Any, List, Tuple

URL_RE = re.compile(r"https?://[^\s<>\"'\]）】》]+", re.IGNORECASE)

SENSITIVE_URL_PARAMS = frozenset({
    "phone", "mobile", "tel", "telephone", "email", "mail", "address", "addr",
    "idcard", "id_card", "identity", "access_token", "auth_token", "refresh_token",
    "token", "auth", "api_key", "apikey", "secret", "password", "passwd", "pwd",
    "session", "session_id", "cookie",
})

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]{1,64}"
    r"(?:@|\s*(?:\[at\]|\(at\)|（at）)\s*)"
    r"(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,16}"
    r"(?![A-Za-z0-9._%+-])",
    re.IGNORECASE,
)

CN_MOBILE_RE = re.compile(
    r"(?<!\d)"
    r"(?:(?:\(\s*(?:\+|00)?86\s*\)|（\s*(?:\+|00)?86\s*）|(?:\+|00)86)[\s·-]?)?"
    r"1[3-9]\d(?:[\s·-]?\d){8}"
    r"(?!\d)"
)

CN_LANDLINE_RE = re.compile(
    r"(?<!\d)"
    r"(?:(?:\(\s*0\d{2,3}\s*\)|（\s*0\d{2,3}\s*）)\s*|0\d{2,3}[-\s])"
    r"\d{7,8}(?:-\d{1,6})?"
    r"(?!\d)"
)

INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"\+(?!86[\s·-]?1[3-9])\d{1,3}[\s-]?"
    r"(?:\(\d{1,4}\)|\d{1,4})(?:[\s-]?\d{2,5}){2,4}"
    r"(?!\d)"
)

CN_ID_CARD_RE = re.compile(
    r"(?<!\d)"
    r"[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]"
    r"(?!\d)"
)

STRAY_SECRET_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|\bbearer\s+[A-Za-z0-9._~+/=-]{16,})",
    re.IGNORECASE,
)

_LEADING_VERB_PREFIX_RE = re.compile(
    r"^(?:(?:我|他|她|您|咱)?(?:家|公司|目前|现在)?(?:住|在|搬到|寄到|送到|发到|发货到|改到)|"
    r"(?:收货|寄件|详细|家庭|联系|发货|公司)?(?:住址|地址)(?:是|为)?[:：\s]*|"
    r"(?:住在|就在|是在|去|到|从|寄|送|给|在|是|为|于))"
)

_REGION_OPT = (
    r"(?:[\u4e00-\u9fa5]{2,5}(?:省|市|自治区|特别行政区))?"
    r"(?:[\u4e00-\u9fa5]{1,6}(?:市|区|县|旗|镇|乡|街道|新区|开发区|高新区)){0,3}"
)
_LOC_CORE = (
    r"[\u4e00-\u9fa5A-Za-z0-9]{2,14}"
    r"(?:大道|大街|公路|马路|中路|东路|西路|南路|北路|内街|外街|"
    r"路|街|巷|胡同|弄|条|村|小区|花园|公寓|大厦|广场|中心|苑|新村|"
    r"家园|雅居|名邸|华府|公馆|国际|名城|御府|润府|嘉园|别院|庄园|豪庭|写字楼)"
)
_BUILDING_SEG = r"(?:[一二三四五六七八九十\d]{1,2}期)?(?:[A-Za-z\d一二三四五六七八九十]{1,4}(?:号院|号楼|栋|幢|座|单元|梯))"
_ROOM_SEG = r"(?:[A-Za-z]?\d{1,5}[室房户]|(?:\d{1,2}|[一二三四五六七八九十]{1,2})[楼层][A-Za-z]?\d{2,5}[室房户]?)"
_STREET_NUM_SEG = (
    r"(?:\d{1,5}[甲乙丙丁]?(?:号院|号楼|弄|号(?![线厅台码位人车球]|电池|技师|选手|座位|窗口|口)))"
    r"(?:[\s-]?(?:[A-Za-z\d一二三四五六七八九十]{1,4}(?:号楼|栋|幢|座|单元|梯|楼|层)|[A-Za-z]?\d{1,5}[室房户]?)){0,4}"
)
_BUILDING_TAIL_SEG = (
    r"(?:"
    + _BUILDING_SEG
    + r"(?:[\s-]?(?:[A-Za-z\d一二三四五六七八九十]{1,4}(?:号楼|栋|幢|座|单元|梯|楼|层)|[A-Za-z]?\d{1,5}[室房户]?)){0,4}"
    r"|"
    + _ROOM_SEG
    + r")"
)

CN_DETAILED_ADDRESS_RE = re.compile(
    _REGION_OPT + _LOC_CORE + r"[\s-]?(?:" + _STREET_NUM_SEG + r"|" + _BUILDING_TAIL_SEG + r")"
)

CN_UNIT_ROOM_RE = re.compile(
    r"(?:[A-Za-z\d一二三四五六七八九十]{1,4}(?:号楼|栋|幢|座))"
    r"(?:"
    r"(?:[A-Za-z\d一二三四五六七八九十]{1,3}单元)(?:[A-Za-z]?\d{2,5}[室房户]?)"
    r"|"
    r"(?:[A-Za-z]?\d{2,5}[室房户])"
    r")"
)


def _sanitize_single_url(url: str, hits: set) -> str:
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    changed = False
    netloc = parsed.netloc
    if "@" in netloc:
        _, hostpart = netloc.rsplit("@", 1)
        netloc = f"[已脱敏]@{hostpart}"
        hits.add("url_param")
        changed = True
    query = parsed.query
    if query:
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        new_pairs = []
        q_changed = False
        for k, v in pairs:
            kl = k.strip().lower()
            if kl in SENSITIVE_URL_PARAMS and v:
                new_pairs.append((k, "REDACTED"))
                hits.add("url_param")
                q_changed = True
            elif v and (EMAIL_RE.search(v) or CN_MOBILE_RE.search(v)):
                new_pairs.append((k, "REDACTED"))
                hits.add("url_param")
                q_changed = True
            else:
                new_pairs.append((k, v))
        if q_changed:
            query = urllib.parse.urlencode(new_pairs, doseq=True)
            changed = True
    fragment = parsed.fragment
    if fragment and (EMAIL_RE.search(fragment) or CN_MOBILE_RE.search(fragment) or STRAY_SECRET_RE.search(fragment)):
        fragment = EMAIL_RE.sub("REDACTED", fragment)
        fragment = CN_MOBILE_RE.sub("REDACTED", fragment)
        fragment = STRAY_SECRET_RE.sub("REDACTED", fragment)
        hits.add("url_param")
        changed = True
    if not changed:
        return url
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, query, fragment))


def redact_pii(text: Any, *, voice_mode: bool = False) -> Tuple[str, List[str]]:
    if not isinstance(text, str) or not text:
        return (text if isinstance(text, str) else ""), []

    hits = set()
    stashed_urls: List[str] = []

    def _stash_url(match):
        raw = match.group(0)
        trail = ""
        while raw and raw[-1] in ".,;:!?)。，；：！？）":
            trail = raw[-1] + trail
            raw = raw[:-1]
        cleaned_url = _sanitize_single_url(raw, hits)
        token = f"\x00URL{len(stashed_urls)}\x00"
        stashed_urls.append(cleaned_url)
        return token + trail

    work = URL_RE.sub(_stash_url, text)

    def _ph(label: str) -> str:
        return label if voice_mode else f"[{label}]"

    def _sub_email(_match):
        hits.add("email")
        return _ph("邮箱")

    work = EMAIL_RE.sub(_sub_email, work)

    def _sub_secret(_match):
        hits.add("secret")
        return _ph("敏感信息")

    work = STRAY_SECRET_RE.sub(_sub_secret, work)

    def _sub_id(_match):
        hits.add("id_card")
        return _ph("身份证号")

    work = CN_ID_CARD_RE.sub(_sub_id, work)

    def _sub_address(match):
        span = match.group(0)
        prefix = ""
        while True:
            pm = _LEADING_VERB_PREFIX_RE.match(span)
            if not pm or pm.end() == 0:
                break
            candidate_rest = span[pm.end():]
            if not candidate_rest:
                break
            prefix += span[:pm.end()]
            span = candidate_rest
        if len(span) < 5:
            return match.group(0)
        hits.add("address")
        return prefix + _ph("详细地址")

    work = CN_DETAILED_ADDRESS_RE.sub(_sub_address, work)

    def _sub_unit_room(_match):
        hits.add("address")
        return _ph("详细地址")

    work = CN_UNIT_ROOM_RE.sub(_sub_unit_room, work)

    def _sub_cn_mobile(match):
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if digits.startswith("0086"):
            digits = digits[4:]
        elif digits.startswith("86") and len(digits) == 13:
            digits = digits[2:]
        if len(digits) == 11 and digits[0] == "1" and digits[1] in "3456789":
            hits.add("phone")
            return _ph("手机号")
        return raw

    work = CN_MOBILE_RE.sub(_sub_cn_mobile, work)

    def _sub_cn_landline(match):
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if 10 <= len(digits) <= 16:
            hits.add("phone")
            return _ph("电话")
        return raw

    work = CN_LANDLINE_RE.sub(_sub_cn_landline, work)

    def _sub_intl_phone(match):
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if 8 <= len(digits) <= 15:
            hits.add("phone")
            return _ph("电话")
        return raw

    work = INTL_PHONE_RE.sub(_sub_intl_phone, work)

    for idx, url in enumerate(stashed_urls):
        work = work.replace(f"\x00URL{idx}\x00", url)

    return work, sorted(hits)


def redact_text(text: Any, *, voice_mode: bool = False) -> str:
    redacted, _ = redact_pii(text, voice_mode=voice_mode)
    return redacted


def redact_structure(obj: Any, *, skip_keys=frozenset()) -> Tuple[Any, List[str]]:
    hits = set()

    def _walk(node):
        if isinstance(node, str):
            out, cats = redact_pii(node)
            hits.update(cats)
            return out
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, dict):
            res = {}
            for k, v in node.items():
                if k in skip_keys:
                    res[k] = copy.deepcopy(v)
                else:
                    res[k] = _walk(v)
            return res
        return node

    return _walk(obj), sorted(hits)
