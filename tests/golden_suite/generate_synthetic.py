#!/usr/bin/env python3
"""Generate the 10 synthetic Golden Test Suite round-1 PDFs and ground truth.

Each PDF is 1-3 pages, digital (text layer), Vietnamese, and targets one
P0/P1 case (a-j).  Ground truth is 100 % correct Markdown written from the
same content definitions (NFC normalised).  Running this script is
deterministic and needs only reportlab, PyMuPDF (not needed here), Pillow and
the bundled DejaVu fonts.

Usage:
    python3 tests/golden_suite/generate_synthetic.py
    python3 tests/golden_suite/generate_synthetic.py --out-dir /tmp/golden
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image, ImageDraw, ImageFont
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    PageBreak,
    PageTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "fonts"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm


def register_fonts() -> None:
    if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_REGULAR)))
    if "DejaVu-Bold" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_BOLD)))


def styles() -> dict:
    register_fonts()
    base = ParagraphStyle(
        "body", fontName="DejaVu", fontSize=10.5, leading=15, spaceAfter=7,
        alignment=TA_LEFT,
    )
    return {
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=8.5, leading=11, spaceAfter=4),
        "cell": ParagraphStyle("cell", parent=base, fontSize=9, leading=12, spaceAfter=0),
        "cell_header": ParagraphStyle(
            "cell_header", parent=base, fontName="DejaVu-Bold", fontSize=9,
            leading=12, spaceAfter=0,
        ),
        "h1": ParagraphStyle("h1", parent=base, fontName="DejaVu-Bold", fontSize=20, leading=26, spaceAfter=14),
        "h2": ParagraphStyle("h2", parent=base, fontName="DejaVu-Bold", fontSize=15, leading=20, spaceAfter=10),
        "h3": ParagraphStyle("h3", parent=base, fontName="DejaVu-Bold", fontSize=12.5, leading=17, spaceAfter=8),
        "h4": ParagraphStyle("h4", parent=base, fontName="DejaVu-Bold", fontSize=11, leading=15, spaceAfter=6),
    }


def _para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(xml_escape(text), style)


def _header_footer(canvas, doc, header_text: str = "TÀI LIỆU GOLDEN SUITE") -> None:
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(MARGIN, PAGE_H - 1.35 * cm, header_text)
    canvas.drawRightString(PAGE_W - MARGIN, 1.15 * cm, f"Trang {canvas.getPageNumber()}")
    canvas.setStrokeColor(colors.HexColor("#999999"))
    canvas.line(MARGIN, PAGE_H - 1.55 * cm, PAGE_W - MARGIN, PAGE_H - 1.55 * cm)
    canvas.restoreState()


class _GoldenDoc(SimpleDocTemplate):
    """SimpleDocTemplate that keeps default page callbacks for build(story)."""

    def build(self, flowables, onFirstPage=None, onLaterPages=None, **kwargs):
        return super().build(
            flowables,
            onFirstPage=onFirstPage or self._golden_first,
            onLaterPages=onLaterPages or self._golden_later,
            **kwargs,
        )


def _simple_doc(pdf_path: Path, header_text: str = "TÀI LIỆU GOLDEN SUITE",
                on_first=None, on_later=None, title: str = "") -> _GoldenDoc:
    def default_page(canvas, doc):
        _header_footer(canvas, doc, header_text)

    doc = _GoldenDoc(
        str(pdf_path), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
        title=title, author="Golden Test Suite generator",
    )
    doc._golden_first = on_first or default_page
    doc._golden_later = on_later or default_page
    return doc


# --------------------------------------------------------------------------- #
# Case a: Vietnamese 1-column structure H1-H4 + header/footer/page numbers
#         + paragraph split across page break, NFC normalised.
# --------------------------------------------------------------------------- #
CASE_A_TARGET = (
    "Trong bước thu thập, nhóm thực hiện lập danh mục tệp đầu vào, ghi lại mã tài liệu, "
    "số trang và ngày tạo tệp để bảo đảm mọi tài liệu đều có thể truy vết. Tiếp theo, "
    "nhóm kiểm tra lớp văn bản của từng tệp bằng công cụ đọc PDF và đánh dấu các tệp "
    "không có lớp văn bản để loại khỏi phạm vi đánh giá tự động. Ở bước trích xuất, hệ "
    "thống chuyển từng trang thành văn bản, giữ nguyên thứ tự đọc, cấu trúc tiêu đề, "
    "danh sách, bảng biểu và công thức. Mỗi kết quả được lưu kèm thông tin về phiên bản "
    "công cụ, thời gian chạy và đường dẫn tệp nguồn. Ở bước đối chiếu, người kiểm tra mở "
    "bản gốc và bản trích xuất cạnh nhau, so sánh từng đoạn văn, từng tiêu đề và từng "
    "hàng của bảng. Những sai khác được ghi vào phiếu theo dõi với mức độ ưu tiên rõ ràng. "
    "Sau khi đối chiếu, nhóm tổng hợp kết quả thành báo cáo, nêu rõ số lượng tài liệu đạt "
    "và chưa đạt, nguyên nhân của từng lỗi và đề xuất cách khắc phục. Quy trình này được "
    "lặp lại cho từng vòng cải tiến để bảo đảm chất lượng không bị giảm so với vòng trước. "
    "Mọi thay đổi về quy trình đều phải được ghi lại trong nhật ký phiên bản để các thành "
    "viên trong nhóm có thể theo dõi và tái lập kết quả khi cần thiết. Báo cáo cuối cùng "
    "được lưu cùng với tệp đầu vào và tệp đầu ra để phục vụ kiểm tra độc lập về sau. "
    "Các số liệu trong báo cáo chỉ được lấy từ kết quả đo thực tế, không sử dụng số ước "
    "lượng hoặc số từ vòng trước nếu không có ghi chú rõ ràng về nguồn gốc và thời điểm đo. "
    "Đối với mỗi tài liệu, người kiểm tra ghi lại mã ca kiểm thử, đường dẫn tệp nguồn, "
    "kích thước tệp và giá trị băm để bảo đảm có thể xác định chính xác tài liệu đã dùng. "
    "Nếu một tài liệu không đạt tiêu chí, phiếu theo dõi phải nêu rõ lỗi thuộc nhóm nào, "
    "ví dụ thứ tự đọc, cấu trúc tiêu đề, danh sách, bảng biểu, công thức hoặc hình ảnh. "
    "Mỗi lỗi cần có ví dụ cụ thể và vị trí trong tệp để người phát triển có thể tìm lại "
    "nhanh chóng. Khi đã sửa lỗi, nhóm chạy lại toàn bộ bộ kiểm thử để bảo đảm không làm "
    "hỏng các trường hợp đã đạt trước đó. Kết quả của mỗi lần chạy được lưu riêng để so "
    "sánh giữa các vòng và ghi rõ chênh lệch so với vòng trước. Báo cáo tổng hợp cuối kỳ "
    "nêu rõ số ca đạt, số ca chưa đạt, nguyên nhân chính và kiến nghị ưu tiên cho vòng kế tiếp."
)
CASE_A_FILLERS = [
    "Bước một: lập danh mục tệp và kiểm tra mã tài liệu.",
    "Bước hai: mở tệp bằng công cụ đọc và xác nhận số trang.",
    "Bước ba: kiểm tra lớp văn bản của từng trang.",
    "Bước bốn: chuyển nội dung sang định dạng Markdown.",
    "Bước năm: so sánh tiêu đề và thứ tự đọc với bản gốc.",
    "Bước sáu: kiểm tra danh sách, bảng biểu và công thức.",
    "Bước bảy: ghi nhận lỗi vào phiếu theo dõi.",
    "Bước tám: tổng hợp kết quả và lập báo cáo vòng đo.",
    "Bước chín: lưu lại tệp đầu ra cùng thông tin phiên bản công cụ.",
    "Bước mười: kiểm tra lại các ca đã đạt để tránh hồi quy.",
    "Bước mười một: cập nhật bảng theo dõi lỗi đã xử lý.",
    "Bước mười hai: rà soát lại các tiêu chí và ngưỡng chấp nhận.",
    "Bước mười ba: chuẩn bị bản tổng hợp cho người phụ trách phê duyệt.",
    "Bước mười bốn: đóng gói mã nguồn, báo cáo và dữ liệu kèm theo.",
    "Bước mười lăm: thông báo kết quả cho các thành viên trong nhóm.",
    "Bước mười sáu: lưu trữ hồ sơ của vòng đo hiện tại.",
]
CASE_A_GT = "\n\n".join([
    "# Báo cáo đánh giá chất lượng tài liệu số",
    "## 1. Giới thiệu chung",
    "### 1.1. Phạm vi đánh giá",
    "#### 1.1.1. Đối tượng áp dụng",
    "Báo cáo này đánh giá chất lượng trích xuất văn bản từ các tệp PDF số có lớp văn bản.",
    "## 2. Phương pháp",
    "### 2.1. Quy trình",
    *CASE_A_FILLERS,
    CASE_A_TARGET,
    "### 2.2. Tiêu chí đánh giá",
    "Độ chính xác văn bản, thứ tự đọc, cấu trúc tiêu đề, bảng biểu và công thức.",
]) + "\n"


def build_case_a(pdf_path: Path) -> str:
    st = styles()
    story = [
        _para("Báo cáo đánh giá chất lượng tài liệu số", st["h1"]),
        _para("1. Giới thiệu chung", st["h2"]),
        _para("1.1. Phạm vi đánh giá", st["h3"]),
        _para("1.1.1. Đối tượng áp dụng", st["h4"]),
        _para("Báo cáo này đánh giá chất lượng trích xuất văn bản từ các tệp PDF số có lớp văn bản.", st["body"]),
        _para("2. Phương pháp", st["h2"]),
        _para("2.1. Quy trình", st["h3"]),
    ]
    story += [_para(text, st["body"]) for text in CASE_A_FILLERS]
    story.append(_para(CASE_A_TARGET, st["body"]))
    story.append(_para("2.2. Tiêu chí đánh giá", st["h3"]))
    story.append(_para("Độ chính xác văn bản, thứ tự đọc, cấu trúc tiêu đề, bảng biểu và công thức.", st["body"]))
    _simple_doc(pdf_path, title="Golden case a").build(story)
    return CASE_A_GT


# --------------------------------------------------------------------------- #
# Case b: two-column reading order.
# --------------------------------------------------------------------------- #
CASE_B_GT = """# Báo cáo nghiên cứu thứ tự đọc hai cột

## 1. Tổng quan

Tài liệu này được dàn thành hai cột trên cùng một trang để kiểm tra thứ tự đọc. Cột trái được đọc trước, sau đó đến cột phải.

Nội dung cột trái tiếp tục với các thông tin về phạm vi và phương pháp. Mỗi đoạn văn là một khối độc lập.

## 2. Kết luận

Cột phải chứa phần kết luận của báo cáo. Hệ thống phải đọc hết cột trái trước khi chuyển sang cột phải.

Kết quả mong đợi là thứ tự đọc đúng theo cột, không trộn lẫn hai cột với nhau.
"""


def build_case_b(pdf_path: Path) -> str:
    st = styles()
    margin = MARGIN
    title_frame = Frame(margin, PAGE_H - 1.9 * cm - 1.6 * cm, PAGE_W - 2 * margin, 1.6 * cm, id="title")
    col_w = (PAGE_W - 2 * margin - 18) / 2
    left_frame = Frame(margin, margin, col_w, PAGE_H - 2 * margin - 2.2 * cm, id="left")
    right_frame = Frame(margin + col_w + 18, margin, col_w, PAGE_H - 2 * margin - 2.2 * cm, id="right")

    doc = BaseDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
        title="Golden case b", author="Golden Test Suite generator",
    )
    doc.addPageTemplates([PageTemplate(id="two_col", frames=[title_frame, left_frame, right_frame])])
    story = [
        _para("Báo cáo nghiên cứu thứ tự đọc hai cột", st["h1"]),
        _para("1. Tổng quan", st["h2"]),
        _para("Tài liệu này được dàn thành hai cột trên cùng một trang để kiểm tra thứ tự đọc. Cột trái được đọc trước, sau đó đến cột phải.", st["body"]),
        _para("Nội dung cột trái tiếp tục với các thông tin về phạm vi và phương pháp. Mỗi đoạn văn là một khối độc lập.", st["body"]),
        _para("2. Kết luận", st["h2"]),
        _para("Cột phải chứa phần kết luận của báo cáo. Hệ thống phải đọc hết cột trái trước khi chuyển sang cột phải.", st["body"]),
        _para("Kết quả mong đợi là thứ tự đọc đúng theo cột, không trộn lẫn hai cột với nhau.", st["body"]),
    ]
    doc.build(story)
    return CASE_B_GT


# --------------------------------------------------------------------------- #
# Case c: lists / sublists, 3 levels, bullets + Vietnamese numbering.
# --------------------------------------------------------------------------- #
CASE_C_ITEMS = [
    (0, "1. ", "Quy trình tiếp nhận hồ sơ"),
    (1, "1.1. ", "Kiểm tra tính đầy đủ của hồ sơ"),
    (2, "a) ", "Đối chiếu danh mục giấy tờ bắt buộc."),
    (2, "đ) ", "Ghi nhận các tài liệu còn thiếu."),
    (1, "1.2. ", "Lập phiếu tiếp nhận"),
    (2, "I. ", "Ghi mã hồ sơ vào sổ theo dõi."),
    (2, "II. ", "In phiếu tiếp nhận cho người nộp."),
    (0, "2. ", "Quy trình xử lý hồ sơ"),
    (1, "- ", "Tiếp nhận và phân loại hồ sơ theo từng lĩnh vực, sau đó chuyển cho bộ phận chuyên môn để kiểm tra và xử lý trong thời hạn quy định."),
    (1, "- ", "Chuyển hồ sơ đến bộ phận chuyên môn."),
    (2, "- ", "Theo dõi thời hạn xử lý."),
]
CASE_C_GT_LINES = ["# Danh mục quy trình tiếp nhận", ""]
for level, marker, text in CASE_C_ITEMS:
    indent = "    " * level
    if marker.strip() == "-":
        marker = "- "
    CASE_C_GT_LINES.append(f"{indent}{marker}{text}")
CASE_C_GT = "\n".join(CASE_C_GT_LINES) + "\n"


def build_case_c(pdf_path: Path) -> str:
    st = styles()
    story = [_para("Danh mục quy trình tiếp nhận", st["h1"]), Spacer(1, 6)]
    for level, marker, text in CASE_C_ITEMS:
        style = ParagraphStyle(
            f"list{level}", parent=st["body"], leftIndent=18 + 22 * level,
            firstLineIndent=0, spaceAfter=3,
        )
        story.append(_para(f"{marker}{text}", style))
    _simple_doc(pdf_path, title="Golden case c").build(story)
    return CASE_C_GT


# --------------------------------------------------------------------------- #
# Case d: table with full grid lines.
# --------------------------------------------------------------------------- #
CASE_D_ROWS = [
    ["Chỉ tiêu", "Năm 2023", "Năm 2024", "Thay đổi"],
    ["Doanh thu", "120", "150", "+25%"],
    ["Chi phí", "80", "95", "+18,75%"],
    ["Lợi nhuận", "40", "55", "+37,5%"],
    ["Nhân sự", "120", "135", "+12,5%"],
]
CASE_D_GT = (
    "## Bảng 1. Chỉ tiêu tài chính\n\n"
    "| Chỉ tiêu | Năm 2023 | Năm 2024 | Thay đổi |\n"
    "|---|---|---|---|\n"
    "| Doanh thu | 120 | 150 | +25% |\n"
    "| Chi phí | 80 | 95 | +18,75% |\n"
    "| Lợi nhuận | 40 | 55 | +37,5% |\n"
    "| Nhân sự | 120 | 135 | +12,5% |\n"
)


def build_case_d(pdf_path: Path) -> str:
    st = styles()
    data = [[_para(cell, st["cell_header"] if r == 0 else st["cell"]) for cell in row]
            for r, row in enumerate(CASE_D_ROWS)]
    table = Table(data, colWidths=[150, 95, 95, 95], repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.7, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story = [_para("Bảng 1. Chỉ tiêu tài chính", st["h2"]), table]
    _simple_doc(pdf_path, title="Golden case d").build(story)
    return CASE_D_GT


# --------------------------------------------------------------------------- #
# Case e: booktabs-style table, >= 5 columns, horizontal rules only.
# --------------------------------------------------------------------------- #
CASE_E_ROWS = [
    ["Phương án", "Vốn ban đầu", "Chi phí năm 1", "Chi phí năm 2", "Doanh thu năm 2", "Hiệu quả"],
    ["A", "100", "20", "25", "140", "Cao"],
    ["B", "150", "30", "35", "200", "Trung bình"],
    ["C", "80", "15", "18", "105", "Thấp"],
    ["D", "120", "22", "28", "175", "Cao"],
]
CASE_E_GT = (
    "## Bảng 2. So sánh các phương án đầu tư\n\n"
    "| Phương án | Vốn ban đầu | Chi phí năm 1 | Chi phí năm 2 | Doanh thu năm 2 | Hiệu quả |\n"
    "|---|---|---|---|---|---|\n"
    "| A | 100 | 20 | 25 | 140 | Cao |\n"
    "| B | 150 | 30 | 35 | 200 | Trung bình |\n"
    "| C | 80 | 15 | 18 | 105 | Thấp |\n"
    "| D | 120 | 22 | 28 | 175 | Cao |\n"
)


def build_case_e(pdf_path: Path) -> str:
    st = styles()
    data = [[_para(cell, st["cell_header"] if r == 0 else st["cell"]) for cell in row]
            for r, row in enumerate(CASE_E_ROWS)]
    table = Table(data, colWidths=[64, 78, 78, 78, 88, 78], repeatRows=1)
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story = [_para("Bảng 2. So sánh các phương án đầu tư", st["h2"]), table]
    _simple_doc(pdf_path, title="Golden case e").build(story)
    return CASE_E_GT


# --------------------------------------------------------------------------- #
# Case f: table with merged cells (colspan/rowspan) + multi-line cells.
# --------------------------------------------------------------------------- #
CASE_F_GT = """## Bảng 3. Kết quả theo nhóm

<table>
<tr><th rowspan="2">Nhóm</th><th colspan="2">Kết quả 6 tháng đầu năm</th><th rowspan="2">Ghi chú</th></tr>
<tr><th>Kế hoạch</th><th>Thực tế</th></tr>
<tr><td rowspan="2">Miền Bắc</td><td>100</td><td>110</td><td>Vượt kế hoạch,<br>duy trì tăng trưởng</td></tr>
<tr><td>200</td><td>190</td><td>Đạt mục tiêu</td></tr>
<tr><td>Miền Nam</td><td>150</td><td>165</td><td>Ghi nhận<br>kết quả tích cực</td></tr>
</table>
"""


def build_case_f(pdf_path: Path) -> str:
    st = styles()
    h = st["cell_header"]
    c = st["cell"]
    data = [
        [_para("Nhóm", h), _para("Kết quả 6 tháng đầu năm", h), "", _para("Ghi chú", h)],
        ["", _para("Kế hoạch", h), _para("Thực tế", h), ""],
        [_para("Miền Bắc", c), _para("100", c), _para("110", c),
         _para("Vượt kế hoạch,<br/>duy trì tăng trưởng", c)],
        ["", _para("200", c), _para("190", c), _para("Đạt mục tiêu", c)],
        [_para("Miền Nam", c), _para("150", c), _para("165", c),
         _para("Ghi nhận<br/>kết quả tích cực", c)],
    ]
    table = Table(data, colWidths=[80, 85, 85, 200])
    table.setStyle(TableStyle([
        ("SPAN", (0, 0), (0, 1)),
        ("SPAN", (1, 0), (2, 0)),
        ("SPAN", (3, 0), (3, 1)),
        ("SPAN", (0, 2), (0, 3)),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story = [_para("Bảng 3. Kết quả theo nhóm", st["h2"]), table]
    _simple_doc(pdf_path, title="Golden case f").build(story)
    return CASE_F_GT


# --------------------------------------------------------------------------- #
# Case g: table spanning 2-3 pages with repeated header row.
# --------------------------------------------------------------------------- #
CASE_G_ROWS = [["Mã hồ sơ", "Đơn vị", "Số tiền", "Trạng thái"]]
for i in range(1, 25):
    CASE_G_ROWS.append([
        f"HS-{i:03d}",
        f"Đơn vị {((i - 1) % 6) + 1}",
        f"{(i * 17) % 90 + 10}",
        "Đã duyệt" if i % 3 else "Chờ duyệt",
    ])
CASE_G_GT = (
    "## Bảng 4. Danh sách hồ sơ thanh toán\n\n"
    "| Mã hồ sơ | Đơn vị | Số tiền | Trạng thái |\n"
    "|---|---|---|---|\n"
    + "\n".join("| " + " | ".join(row) + " |" for row in CASE_G_ROWS[1:])
    + "\n"
)


def build_case_g(pdf_path: Path) -> str:
    st = styles()
    data = [[_para(cell, st["cell_header"] if r == 0 else st["cell"]) for cell in row]
            for r, row in enumerate(CASE_G_ROWS)]
    table = Table(data, colWidths=[100, 120, 110, 120], rowHeights=[30] + [33] * 24, repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#666666")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story = [_para("Bảng 4. Danh sách hồ sơ thanh toán", st["h2"]), table]
    _simple_doc(pdf_path, title="Golden case g").build(story)
    return CASE_G_GT


# --------------------------------------------------------------------------- #
# Case h: LaTeX inline + block (fraction, sum, matrix).
# --------------------------------------------------------------------------- #
CASE_H_LINES = [
    ("h1", "Công thức mẫu"),
    ("body", "Công thức bậc hai có dạng $ax^2 + bx + c = 0$."),
    ("body", "Diện tích hình tròn được tính bởi $S = \\pi r^2$."),
    ("math", "$$\\frac{a}{b} + \\sum_{i=1}^{n} x_i$$"),
    ("math", "$$A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}$$"),
]
CASE_H_GT = "\n\n".join(text for _, text in CASE_H_LINES) + "\n"


def build_case_h(pdf_path: Path) -> str:
    st = styles()
    math_style = ParagraphStyle(
        "math", parent=st["body"], fontName="DejaVu", fontSize=10.5, leading=16,
        leftIndent=18, spaceBefore=4, spaceAfter=10,
    )
    story = []
    for kind, text in CASE_H_LINES:
        if kind == "h1":
            story.append(_para(text, st["h1"]))
        elif kind == "math":
            story.append(_para(text, math_style))
        else:
            story.append(_para(text, st["body"]))
    _simple_doc(pdf_path, title="Golden case h").build(story)
    return CASE_H_GT


# --------------------------------------------------------------------------- #
# Case i: vector bar chart + caption + axis labels.
# --------------------------------------------------------------------------- #
CASE_I_AXIS_LABELS = ["Quý 1", "Quý 2", "Quý 3", "Quý 4", "Đơn vị: tỷ đồng"]
CASE_I_GT = """# Biểu đồ doanh thu

![Biểu đồ cột doanh thu theo quý](vector_chart.png)

Hình 1. Biểu đồ cột doanh thu theo quý.
"""


def build_case_i(pdf_path: Path) -> str:
    st = styles()
    register_fonts()
    values = [12, 18, 15, 22]
    labels = ["Quý 1", "Quý 2", "Quý 3", "Quý 4"]
    d = Drawing(440, 230)
    base_y, left_x = 45, 60
    bar_w, gap, scale = 48, 34, 5.5
    # axes
    d.add(Line(left_x - 10, base_y, left_x - 10, base_y + 160, strokeColor=colors.black, strokeWidth=1))
    d.add(Line(left_x - 10, base_y, 420, base_y, strokeColor=colors.black, strokeWidth=1))
    d.add(String(left_x - 10, base_y + 172, "Đơn vị: tỷ đồng", fontName="DejaVu", fontSize=9))
    for idx, (val, label) in enumerate(zip(values, labels)):
        x = left_x + 10 + idx * (bar_w + gap)
        h = val * scale
        d.add(Rect(x, base_y, bar_w, h, fillColor=colors.HexColor("#3E6FB0"), strokeColor=colors.black, strokeWidth=0.5))
        d.add(String(x + bar_w / 2, base_y + h + 5, str(val), fontName="DejaVu", fontSize=9, textAnchor="middle"))
        d.add(String(x + bar_w / 2, base_y - 16, label, fontName="DejaVu", fontSize=9, textAnchor="middle"))
    caption = _para("Hình 1. Biểu đồ cột doanh thu theo quý.", st["body"])
    story = [_para("Biểu đồ doanh thu", st["h1"]), d, Spacer(1, 6), caption]
    _simple_doc(pdf_path, title="Golden case i").build(story)
    return CASE_I_GT


# --------------------------------------------------------------------------- #
# Case j: raster image + repeated logo in header/footer + footnote/callout.
# --------------------------------------------------------------------------- #
CASE_J_GT = """# Bản tin nội bộ

![Hình 2. Sơ đồ quy trình xử lý yêu cầu](raster_figure.png)

Hình 2. Sơ đồ quy trình xử lý yêu cầu.

Ghi chú: Số liệu trong hình được làm tròn đến hàng đơn vị.

## Phụ lục

Bảng theo dõi được cập nhật hằng tuần.
"""


def _pil_font(size: int):
    try:
        return ImageFont.truetype(str(FONT_REGULAR), size)
    except Exception:
        return ImageFont.load_default()


def _make_logo(path: Path) -> None:
    img = Image.new("RGB", (300, 80), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 299, 79], outline=(40, 80, 140), width=6)
    draw.text((28, 20), "LOGO NỘI BỘ", fill=(40, 80, 140), font=_pil_font(34))
    img.save(path)


def _make_raster_figure(path: Path) -> None:
    img = Image.new("RGB", (1100, 560), (245, 248, 252))
    draw = ImageDraw.Draw(img)
    boxes = [(40, 180, 340, 380), (400, 180, 700, 380), (760, 180, 1060, 380)]
    titles = ["Bước 1: Tiếp nhận", "Bước 2: Kiểm tra", "Bước 3: Phê duyệt"]
    colors_ = [(62, 111, 176), (76, 150, 120), (176, 110, 62)]
    for (x0, y0, x1, y1), title, fill in zip(boxes, titles, colors_):
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(30, 30, 30), width=4)
        draw.text((x0 + 24, y0 + 82), title, fill="white", font=_pil_font(34))
    for x in (340, 700):
        draw.line([x + 10, 280, x + 50, 280], fill=(30, 30, 30), width=8)
        draw.polygon([(x + 48, 264), (x + 48, 296), (x + 68, 280)], fill=(30, 30, 30))
    img.save(path)


def build_case_j(pdf_path: Path, assets_dir: Path) -> str:
    st = styles()
    assets_dir.mkdir(parents=True, exist_ok=True)
    logo_path = assets_dir / "logo.png"
    raster_path = assets_dir / "raster_figure.png"
    _make_logo(logo_path)
    _make_raster_figure(raster_path)

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.drawImage(str(logo_path), MARGIN, PAGE_H - 1.55 * cm, width=3.2 * cm, height=0.85 * cm, mask="auto")
        canvas.setFont("DejaVu", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.3 * cm, "Bản tin nội bộ")
        canvas.drawImage(str(logo_path), PAGE_W - MARGIN - 2.2 * cm, 0.75 * cm, width=2.2 * cm, height=0.6 * cm, mask="auto")
        canvas.drawRightString(PAGE_W - MARGIN - 2.5 * cm, 0.95 * cm, f"Trang {canvas.getPageNumber()}")
        canvas.restoreState()

    story = [
        _para("Bản tin nội bộ", st["h1"]),
        RLImage(str(raster_path), width=15 * cm, height=7.6 * cm),
        Spacer(1, 6),
        _para("Hình 2. Sơ đồ quy trình xử lý yêu cầu.", st["body"]),
        _para("Ghi chú: Số liệu trong hình được làm tròn đến hàng đơn vị.", st["body"]),
        PageBreak(),
        _para("Phụ lục", st["h2"]),
        _para("Bảng theo dõi được cập nhật hằng tuần.", st["body"]),
    ]
    doc = _simple_doc(pdf_path, title="Golden case j", on_first=on_page, on_later=on_page)
    doc.build(story)
    return CASE_J_GT


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    synth = out_dir / "synthetic"
    gt_dir = out_dir / "ground_truth"
    assets = out_dir / "assets"
    synth.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("a", "Vietnamese one-column structure H1-H4, header/footer/page numbers, paragraph across page break, NFC",
         "case_a_vn_structure", build_case_a,
         ["structure", "headings", "heading_levels", "header_footer", "page_numbers", "paragraph_page_break", "nfc"],
         None, [], {}),
        ("b", "Two-column reading order", "case_b_two_column", build_case_b,
         ["two_column", "reading_order"], None, [], {}),
        ("c", "Lists and sublists (3 levels, bullets + Vietnamese numbering, multi-line item)", "case_c_lists", build_case_c,
         ["lists", "sublists", "list_levels", "multiline_item"], None, [], {}),
        ("d", "Table with full grid lines", "case_d_table_grid", build_case_d,
         ["table", "grid_table"], "simple", [], {}),
        ("e", "Booktabs-style table, 6 columns, horizontal rules only", "case_e_table_booktabs", build_case_e,
         ["table", "booktabs", "wide_table"], "simple", [], {}),
        ("f", "Table with merged cells (colspan/rowspan) and multi-line cells", "case_f_table_merged", build_case_f,
         ["table", "merged_cells", "colspan", "rowspan", "multiline_cell"], "merged", [], {}),
        ("g", "Table spanning 2 pages with repeated header", "case_g_table_multipage", build_case_g,
         ["table", "multipage_table", "repeated_header"], "multipage", [], {}),
        ("h", "LaTeX inline and block (fractions, sums, matrices)", "case_h_latex", build_case_h,
         ["latex", "inline_math", "block_math", "matrix"], None, [], {}),
        ("i", "Vector bar chart + caption + axis labels", "case_i_vector_chart", build_case_i,
         ["vector_chart", "image", "caption", "axis_label_leakage"], None, CASE_I_AXIS_LABELS,
         {"imageFile1.png": "vector_chart.png", "vector_chart.png": "vector_chart.png"}),
        ("j", "Raster image + repeated logo header/footer + footnote/callout", "case_j_raster_logo", build_case_j,
         ["raster_image", "logo", "header_footer", "footnote"], None, [],
         {"imageFile1.png": "raster_figure.png", "raster_figure.png": "raster_figure.png"}),
    ]

    cases = []
    for cid, title, stem, builder, covers, table_group, axis_labels, aliases in builders:
        pdf_path = synth / f"{stem}.pdf"
        if cid == "j":
            gt = builder(pdf_path, assets)
        else:
            gt = builder(pdf_path)
        gt_path = gt_dir / f"{stem}.md"
        gt_path.write_text(gt, encoding="utf-8")
        cases.append({
            "case_id": cid,
            "title": title,
            "pdf": f"synthetic/{stem}.pdf",
            "ground_truth_file": f"{stem}.md",
            "covers": covers,
            "table_group": table_group,
            "axis_labels": axis_labels,
            "image_aliases": aliases,
            "pages": "see PDF",
        })

    meta_path = out_dir / "synthetic_cases.json"
    meta_path.write_text(json.dumps({
        "suite": "golden_suite_round1",
        "scope": "digital PDF -> Markdown; scanned PDFs excluded",
        "generator": "tests/golden_suite/generate_synthetic.py",
        "ground_truth_normalization": "NFC",
        "cases": cases,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} PDFs to {synth}")
    print(f"Wrote {len(cases)} ground-truth files to {gt_dir}")
    print(f"Wrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
