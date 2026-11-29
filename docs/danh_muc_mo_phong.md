# Danh mục mô phỏng

Workflow **Danh mục mô phỏng** đọc kho DuckDB của lượt **Khuyến nghị hằng ngày** trên nhánh mặc định. Mỗi phiên tạo một bản ghi JSON bất biến trên nhánh `paper-state`. Báo cáo trên nhánh này và lệnh Telegram `/mophong` đọc cùng sổ. Có thể chạy thủ công trong Actions. Nếu nguồn chậm, kiểm tra ngày giá và tỷ lệ mã có tín hiệu trong nhật ký phiên. Báo cáo và sổ mô phỏng trên GitHub có cùng quyền hiển thị với repo.

## Vốn và chiến lược

Mặc định mỗi danh mục nhận 100 triệu đồng tiền ảo, xét lại sau 5 phiên quan sát, tối đa 5 mã, mục tiêu 20% mỗi mã và 35% mỗi ngành. Chiến lược chia đều là đối chứng trên toàn bộ mã đủ điều kiện. VN-Index là mốc so sánh giá. Danh sách mã lấy từ `[signals].daily`. Cấu hình khởi tạo nằm ở `[paper]` trong `config/settings.toml`. Mỗi sổ khóa vốn, chi phí, danh sách mã và phiên bản quy tắc từ phiên đầu. Muốn thử ngân sách khác song song, dùng thư mục mới.

| Danh mục | Quy tắc |
|---|---|
| Cơ bản | 70% chất lượng FA và 30% điểm định giá |
| Kỹ thuật | Điểm kỹ thuật của phần mềm |
| Vĩ mô và ngành | 70% vĩ mô ngành, 30% kỹ thuật |
| Kết hợp | 30% FA, 15% định giá, 35% TA, 20% vĩ mô ngành |
| Kết hợp giảm trần ngành | Cùng mô hình kết hợp, trần ngành giảm một nửa |
| Chia đều | Phân bổ đều theo tập mã giao dịch được |
| Danh mục đề xuất | Có sổ tiền và vị thế riêng, dùng phiên bản kết hợp trong giai đoạn tích lũy bằng chứng |

Điểm định giá = 50 + 100 × (giá trị hợp lý / giá − 1), giới hạn 0–100. Điểm vĩ mô ngành quy từ −1…1 về 0…100 sau khi kiểm tra độ phủ. Bản kết hợp yêu cầu FA và TA, chia lại trọng số còn dùng được nếu thiếu định giá hoặc vĩ mô. Các chiến lược chủ động chọn theo thứ hạng từ 50 điểm. Mô hình có vĩ mô giảm một nửa tỷ trọng mục tiêu khi điểm vĩ mô chung dưới −0,25. Phiên thiếu tín hiệu của hơn một phần ba tập mã sẽ hoãn cơ cấu. Mã thiếu dữ liệu đang giữ được duy trì với tỷ trọng hiện có.

### Tạo sổ vốn riêng trực tiếp trên GitHub

Mở **Actions → Danh mục mô phỏng → Run workflow** trên nhánh mặc định. Nhập tên sổ như `thu-200tr` và vốn ảo `200000000` (đồng), sau đó chạy. Sổ mới bắt đầu ở phiên quan sát đầu tiên, tự cập nhật cùng các sổ khác sau mỗi lượt hằng ngày. Đọc bằng `/mophong adaptive thu-200tr` hoặc mở thư mục `books/thu-200tr` trên nhánh `paper-state`. Tên và vốn ảo sẽ xuất hiện trong repo công khai.

## Khớp lệnh và học qua từng phiên

- Quyết định được lập sau phiên và đóng dấu giờ quan sát thực tế. Chỉ khớp ở mở cửa phiên kế tiếp nếu quyết định đã tồn tại trước giờ mở cửa. Bỏ lỡ phiên, thiếu giá, không có khối lượng hoặc chạm giới hạn giá bất lợi sẽ làm lệnh hết hiệu lực. Chi phí dùng phí hai chiều, thuế bán từ cấu hình backtest và trượt giá giả định. Sổ không vay tiền. Tiền bán chờ hai phiên quan sát. Lệnh theo lô, giới hạn theo thanh khoản bình quân đã biết khi ra quyết định. Chênh lệch tỷ trọng dưới 2 điểm phần trăm được giữ nguyên trừ khi thoát hết.
- Biến động giá trị vị thế dùng tỷ lệ giá điều chỉnh trên cùng phiên bản dữ liệu. Khi có quyền, đơn vị cổ phiếu tương đương có thể lẻ. Đây là giả định tái đầu tư theo chuỗi điều chỉnh. Sổ không tái hiện ngày trả cổ tức, thứ tự hàng đợi hay khớp lệnh thực tế trong phiên.
- Lưu điểm, giá và vùng mua, kỳ BCTC, kỳ dữ liệu vĩ mô, giờ quan sát, mã cấu hình, các mã bị loại, mục tiêu, giá khớp và chi phí. Kỳ số liệu khác ngày công bố. Hệ thống chỉ ra quyết định từ ảnh chụp đã thực sự quan sát; không lấy BCTC hiện tại để dựng lại quyết định quá khứ.
- Lãi/lỗ ròng bằng lãi đã thực hiện cộng lãi chưa thực hiện. So với giữ nguyên vị thế đầu kỳ để đo tác động của các giao dịch. Tách đóng góp thị trường, ngành, cổ phiếu và chi phí giao dịch. Mốc ngành dùng bình quân các mã có giá cùng kỳ trong tập theo dõi (cần từ hai mã). Phần thiếu đối chiếu có dòng riêng. Các điểm FA/TA/vĩ mô hỗ trợ so lại luận điểm, chưa đủ để kết luận nhân quả.
- Sau 60 khoảng quan sát, so mỗi ứng viên với chia đều trong ba khoảng 20 kỳ. Ứng viên cần ít nhất 20 kỳ có vị thế, thắng ít nhất hai khoảng và cả cửa sổ sau chi phí, trong ngân sách sụt vốn. Chọn theo lợi suất trừ mức sụt vốn. Nếu chưa có ứng viên đạt, giữ chiến lược hiện tại khi còn trong ngân sách; nếu vượt thì đặt mục tiêu tiền mặt. Danh mục đề xuất tiếp tục chạy trên dữ liệu mới sau quyết định. Ngưỡng sụt vốn là điều kiện chọn mô hình, không bảo đảm mức lỗ tối đa của danh mục.
- Sổ và báo cáo chỉ ghi giao dịch mô phỏng. Nhật ký thật, tài khoản môi giới và điểm khuyến nghị gốc độc lập.

## Chạy tại máy

Tại thư mục repo sau khi cài `pip install -e .`:

```bash
python -m vnsa.paper demo
python -m vnsa.paper report --dir data/paper-demo
python -m vnsa.paper run --capital 200000000 --max-dd 0.12 --dir data/paper/thu-nghiem
python -m vnsa.paper report --dir data/paper/thu-nghiem
```

`run` đọc kho hiện có sau khi chạy `analyze` cho danh sách đang theo dõi. Dùng cùng thư mục cho các phiên sau. `demo` chạy 85 phiên với ba mã mẫu, FA và vĩ mô giả định, để kiểm tra quy trình. Ở phiên đầu tiên hệ thống chỉ lập mục tiêu và lệnh chờ. Trên Telegram, dùng `/mophong` để xem sổ mô phỏng và `/danhmuc` cho sổ giao dịch cá nhân.
