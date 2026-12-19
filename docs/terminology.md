# TỪ ĐIỂN THUẬT NGỮ (TERMINOLOGY)

Tài liệu này tổng hợp các thuật ngữ cốt lõi được sử dụng trong hệ thống phát hiện xâm nhập mạng xe thông minh (IoV IDS) dựa trên Học liên kết và Học liên tục.

### 1. Cơ sở hạ tầng mạng (Network Infrastructure)
- **IoV (Internet of Vehicles):** Mạng Internet của các phương tiện giao thông. Mở rộng từ khái niệm VANET, IoV bao gồm sự kết nối giữa Xe với Xe (V2V), Xe với Hạ tầng (V2I), và Xe với Đám mây (V2C).
- **CAN bus (Controller Area Network):** Giao thức truyền thông nối tiếp tiêu chuẩn, đóng vai trò như "hệ thần kinh" bên trong xe ô tô (In-Vehicle Network), cho phép các ECU giao tiếp với nhau mà không cần máy chủ trung tâm. Giao thức này không có tính năng xác thực và mã hóa nguyên bản.
- **ECU (Electronic Control Unit):** Bộ điều khiển điện tử trên xe, quản lý các chức năng cụ thể (như động cơ, phanh, túi khí). Mỗi ECU là một node trên mạng CAN.
- **RSU (Road Side Unit):** Các trạm viễn thông đặt ở lề đường (như cột đèn giao thông thông minh), đóng vai trò như Edge Server (Máy chủ biên) kết nối các phương tiện trong khu vực.

### 2. An toàn thông tin và Phát hiện xâm nhập (Security & IDS)
- **IDS (Intrusion Detection System):** Hệ thống phát hiện xâm nhập. Trong ngữ cảnh CAN bus, nó phân tích lưu lượng mạng để nhận diện các gói tin độc hại.
- **Anomaly-based IDS:** Phương pháp phát hiện dựa trên sự bất thường. Mô hình học các hành vi "bình thường", mọi tín hiệu chênh lệch với mức bình thường này sẽ bị đánh dấu là tấn công. (Khác với Signature-based IDS chỉ phát hiện các cuộc tấn công đã có mẫu sẵn).
- **DoS (Denial of Service):** Tấn công từ chối dịch vụ. Tin tặc bơm một lượng lớn thông điệp có độ ưu tiên cao (Arbitration ID thấp, VD: `0x000`) vào CAN bus để vô hiệu hóa các ECU hợp pháp.
- **Spoofing (Giả mạo):** Tin tặc đóng giả làm một ECU hợp pháp để gửi thông điệp sai lệch (ví dụ: gửi lệnh báo tốc độ ảo).
- **Fuzzing:** Tấn công tiêm các gói tin chứa dữ liệu payload ngẫu nhiên nhằm làm hệ thống bị lỗi hoặc phản hồi ngoài ý muốn.

### 3. Học máy và Kiến trúc AI (Machine Learning & AI Architectures)
- **Deep Learning (DL - Học sâu):** Nhánh của AI sử dụng mạng nơ-ron đa tầng. Có khả năng tự trích xuất đặc trưng trực tiếp từ dữ liệu thô (như gói tin CAN) mà không cần chuyên gia định nghĩa luật.
- **Sequential Models (Mô hình chuỗi):** Các kiến trúc mạng nơ-ron thiết kế riêng cho dữ liệu chuỗi thời gian, bao gồm **RNN**, **LSTM** (Long Short-Term Memory), và **GRU** (Gated Recurrent Unit). Rất phù hợp với dữ liệu truyền tin liên tục của CAN bus.
- **Attention Mechanism (Cơ chế chú ý):** Kỹ thuật cho phép mô hình AI "tập trung" vào các phần quan trọng nhất của chuỗi đầu vào (ví dụ: các byte cụ thể bị nhiễu) thay vì xử lý dàn trải.

### 4. Học liên kết và Dữ liệu phân tán (Federated Learning & Distributed Data)
- **FL (Federated Learning - Học liên kết):** Phương pháp huấn luyện AI phân tán, trong đó dữ liệu cục bộ không bao giờ rời khỏi thiết bị (xe). Các xe chỉ gửi "tham số" hoặc "kiến thức" của mô hình lên Server để tổng hợp.
- **IID (Independent and Identically Distributed):** Dữ liệu độc lập và phân phối đồng nhất. Trạng thái lý tưởng trong học máy tập trung.
- **Non-IID (Not IID):** Dữ liệu phân phối không đồng nhất. Các xe có lượng dữ liệu khác nhau, gặp các loại tấn công khác nhau, tạo ra sự thiên lệch.
- **Data Heterogeneity:** Sự không đồng nhất về dữ liệu (đồng nghĩa với Non-IID).
- **Model Heterogeneity:** Sự không đồng nhất về cấu trúc mô hình. Các xe có năng lực tính toán khác nhau sẽ chạy các mô hình AI khác nhau (Xe A chạy CNN, xe B chạy GRU).

### 5. Học liên tục và Tối ưu hóa (Continual Learning & Optimization)
- **Continual Learning / Class-incremental Learning:** Năng lực học các tác vụ/kiểu tấn công mới tuần tự theo thời gian mà không cần phải huấn luyện lại từ đầu với bộ dữ liệu cũ.
- **Catastrophic Forgetting (Quên thảm họa):** Hiện tượng mô hình AI quên mất cách xử lý các tác vụ cũ sau khi được huấn luyện trên tác vụ mới.
- **Local Replay Memory:** Bộ nhớ đệm cục bộ lưu giữ một lượng nhỏ dữ liệu của các loại tấn công cũ để AI "ôn tập".
- **KD (Knowledge Distillation - Chưng cất tri thức):** Kỹ thuật chuyển giao kiến thức, ép mô hình ở thời điểm $t$ bắt chước các quyết định của chính nó ở thời điểm $t-1$ để chống quên.

### 6. Đột phá và Bảo mật Nâng cao (Advanced Concepts in Project)
- **Semantic Prototypes (Nguyên mẫu ngữ nghĩa):** Thay vì gửi trọng số mô hình (weights), các xe sẽ ánh xạ đặc trưng của gói tin thành một vector đại diện (Ví dụ $R^{128}$) và gửi vector này lên Server. Giúp giải quyết Model Heterogeneity.
- **Poisoning / Byzantine Attacks:** Kẻ tấn công không thèm hack vào mạng CAN nữa, mà hack trực tiếp vào quá trình Federated Learning bằng cách cố tình gửi các tham số/Prototypes sai lệch lên Server để làm hỏng mô hình toàn cục.
- **Temporal-semantic trust (Độ tin cậy ngữ nghĩa và thời gian):** Cơ chế phòng thủ của hệ thống. Đánh giá sự trung thực của một xe dựa trên độ ổn định của dữ liệu theo thời gian và sự đồng thuận với các xe khác, thay vì dùng các cơ chế mã hóa toán học nặng nề.
- **Legitimate Drift (Trôi dạt hợp lệ):** Sự thay đổi tự nhiên của dữ liệu do yếu tố môi trường (VD: hao mòn cảm biến, xe chuyển từ đô thị ra cao tốc). Hệ thống cần phân biệt được điều này với tấn công Poisoning.
