# Báo cáo đánh giá chất lượng tài liệu số

## 1. Giới thiệu chung

### 1.1. Phạm vi đánh giá

#### 1.1.1. Đối tượng áp dụng

Báo cáo này đánh giá chất lượng trích xuất văn bản từ các tệp PDF số có lớp văn bản.

## 2. Phương pháp

### 2.1. Quy trình

Bước một: lập danh mục tệp và kiểm tra mã tài liệu.

Bước hai: mở tệp bằng công cụ đọc và xác nhận số trang.

Bước ba: kiểm tra lớp văn bản của từng trang.

Bước bốn: chuyển nội dung sang định dạng Markdown.

Bước năm: so sánh tiêu đề và thứ tự đọc với bản gốc.

Bước sáu: kiểm tra danh sách, bảng biểu và công thức.

Bước bảy: ghi nhận lỗi vào phiếu theo dõi.

Bước tám: tổng hợp kết quả và lập báo cáo vòng đo.

Bước chín: lưu lại tệp đầu ra cùng thông tin phiên bản công cụ.

Bước mười: kiểm tra lại các ca đã đạt để tránh hồi quy.

Bước mười một: cập nhật bảng theo dõi lỗi đã xử lý.

Bước mười hai: rà soát lại các tiêu chí và ngưỡng chấp nhận.

Bước mười ba: chuẩn bị bản tổng hợp cho người phụ trách phê duyệt.

Bước mười bốn: đóng gói mã nguồn, báo cáo và dữ liệu kèm theo.

Bước mười lăm: thông báo kết quả cho các thành viên trong nhóm.

Bước mười sáu: lưu trữ hồ sơ của vòng đo hiện tại.

Trong bước thu thập, nhóm thực hiện lập danh mục tệp đầu vào, ghi lại mã tài liệu, số trang và ngày tạo tệp để bảo đảm mọi tài liệu đều có thể truy vết. Tiếp theo, nhóm kiểm tra lớp văn bản của từng tệp bằng công cụ đọc PDF và đánh dấu các tệp không có lớp văn bản để loại khỏi phạm vi đánh giá tự động. Ở bước trích xuất, hệ thống chuyển từng trang thành văn bản, giữ nguyên thứ tự đọc, cấu trúc tiêu đề, danh sách, bảng biểu và công thức. Mỗi kết quả được lưu kèm thông tin về phiên bản công cụ, thời gian chạy và đường dẫn tệp nguồn. Ở bước đối chiếu, người kiểm tra mở bản gốc và bản trích xuất cạnh nhau, so sánh từng đoạn văn, từng tiêu đề và từng hàng của bảng. Những sai khác được ghi vào phiếu theo dõi với mức độ ưu tiên rõ ràng. Sau khi đối chiếu, nhóm tổng hợp kết quả thành báo cáo, nêu rõ số lượng tài liệu đạt và chưa đạt, nguyên nhân của từng lỗi và đề xuất cách khắc phục. Quy trình này được lặp lại cho từng vòng cải tiến để bảo đảm chất lượng không bị giảm so với vòng trước. Mọi thay đổi về quy trình đều phải được ghi lại trong nhật ký phiên bản để các thành viên trong nhóm có thể theo dõi và tái lập kết quả khi cần thiết. Báo cáo cuối cùng được lưu cùng với tệp đầu vào và tệp đầu ra để phục vụ kiểm tra độc lập về sau. Các số liệu trong báo cáo chỉ được lấy từ kết quả đo thực tế, không sử dụng số ước lượng hoặc số từ vòng trước nếu không có ghi chú rõ ràng về nguồn gốc và thời điểm đo. Đối với mỗi tài liệu, người kiểm tra ghi lại mã ca kiểm thử, đường dẫn tệp nguồn, kích thước tệp và giá trị băm để bảo đảm có thể xác định chính xác tài liệu đã dùng. Nếu một tài liệu không đạt tiêu chí, phiếu theo dõi phải nêu rõ lỗi thuộc nhóm nào, ví dụ thứ tự đọc, cấu trúc tiêu đề, danh sách, bảng biểu, công thức hoặc hình ảnh. Mỗi lỗi cần có ví dụ cụ thể và vị trí trong tệp để người phát triển có thể tìm lại nhanh chóng. Khi đã sửa lỗi, nhóm chạy lại toàn bộ bộ kiểm thử để bảo đảm không làm hỏng các trường hợp đã đạt trước đó. Kết quả của mỗi lần chạy được lưu riêng để so sánh giữa các vòng và ghi rõ chênh lệch so với vòng trước. Báo cáo tổng hợp cuối kỳ nêu rõ số ca đạt, số ca chưa đạt, nguyên nhân chính và kiến nghị ưu tiên cho vòng kế tiếp.

### 2.2. Tiêu chí đánh giá

Độ chính xác văn bản, thứ tự đọc, cấu trúc tiêu đề, bảng biểu và công thức.
