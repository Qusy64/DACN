# PROBLEM FORMULATION
## 1. Bối cảnh nghiên cứu (Context)
Sự phát triển của Internet of Vehicles (IoV) cho phép các phương tiện giao thông (xe ô tô, RSU, đám mây) kết nối và trao đổi dữ liệu liên tục. Tuy nhiên, mạng nội bộ của xe, đặc biệt là Controller Area Network (CAN bus), được thiết kế mà không có cơ chế bảo mật nguyên bản (không mã hóa, không xác thực), khiến nó trở thành mục tiêu béo bở cho các cuộc tấn công mạng (DoS, Spoofing, Fuzzing, Malware). 
Việc sử dụng các Hệ thống phát hiện xâm nhập (IDS) dựa trên Học máy tập trung (Centralized Machine Learning) bộc lộ nhiều điểm yếu: tốn băng thông, độ trễ cao và đặc biệt là vi phạm quyền riêng tư của người lái xe. Khung học liên kết (Federated Learning - FL) được xem là giải pháp tiềm năng khi cho phép các phương tiện huấn luyện mô hình cục bộ và chỉ chia sẻ tham số. Tuy nhiên, việc áp dụng FL vào môi trường IoV thực tế đang vấp phải những rào cản nghiêm trọng.

## 2. Các vấn đề tồn đọng (Problem Statement)

Hệ thống IDS cộng tác trong môi trường IoV phải đối mặt với 4 sự "không đồng nhất" (Heterogeneity) và thách thức về bảo mật:

### 2.1. Dữ liệu không đồng nhất (Data Heterogeneity - Non-IID)
Dữ liệu thu thập bởi các phương tiện là cực kỳ khác biệt ($P_i(X,Y) \neq P_j(X,Y)$):
- **Label skew & Missing-class:** Xe chạy trên cao tốc chủ yếu gặp tấn công DoS, trong khi xe nội đô có thể gặp Spoofing. Một số xe thậm chí chưa từng gặp mã độc.
- **Quantity skew:** Lượng dữ liệu thu được của mỗi xe là khác nhau tùy theo tần suất hoạt động.
Hệ quả: Các thuật toán FL truyền thống (như FedAvg) sẽ bị phân kỳ (weight divergence) và suy giảm độ chính xác khi tổng hợp.

### 2.2. Thời gian không đồng nhất & Vấn đề Quên thảm họa (Temporal Heterogeneity & Catastrophic Forgetting)
Lưu lượng mạng và các chiến lược tấn công liên tục thay đổi theo thời gian ($P_i^t(X,Y) \neq P_i^{t+1}(X,Y)$). Các mô hình IDS tĩnh hiện tại khi được cập nhật để nhận diện loại tấn công mới thường sẽ "quên" mất cách phòng chống các loại tấn công cũ (Catastrophic Forgetting). Đòi hỏi hệ thống phải có khả năng **Học liên tục (Continual Learning)**.

### 2.3. Khác biệt về Kiến trúc Mô hình (Model/Resource Heterogeneity)
Trong mạng IoV, tài nguyên tính toán của các ECU trên mỗi xe là khác nhau. Xe tải có thể chạy mô hình CNN phức tạp, trong khi xe con chỉ có thể chạy GRU nhẹ. FL truyền thống yêu cầu các xe phải chia sẻ chung một kiến trúc mạng ($M_i = M_j$) để cộng trung bình trọng số, điều này là bất khả thi trong thực tế.

### 2.4. Các Node Độc hại và Thiếu độ tin cậy (Adversarial Clients - Poisoning/Byzantine)
Môi trường học liên kết mở ra lỗ hổng cho các "tác nhân độc hại" (Compromised vehicles). Tin tặc có thể thao túng dữ liệu cục bộ (Label flipping) hoặc gửi các bản cập nhật mô hình sai lệch (Model poisoning) để làm mù hệ thống IDS toàn cục. Các phương pháp mã hóa bảo mật truyền thống (SMPC, HE) lại quá nặng nề và không đáp ứng được độ trễ thời gian thực của IoV.

## 3. Câu hỏi Nghiên cứu (Research Questions)
Từ các vấn đề trên, đề tài tập trung trả lời các câu hỏi cốt lõi sau:
1. Làm thế nào để hệ thống IDS học được các cuộc tấn công mới liên tục mà không quên kiến thức cũ trong môi trường luồng dữ liệu non-IID?
2. Bằng cách nào các kiến trúc IDS khác nhau (CNN, GRU, MLP) có thể hợp tác và chia sẻ tri thức hiệu quả mà không cần dùng phương pháp cộng trọng số (weight aggregation) truyền thống?
3. Làm sao để phân biệt được đâu là sự thay đổi dữ liệu hợp lệ (Legitimate Drift) và đâu là hành vi sai lệch do tin tặc cố tình phá hoại (Byzantine/Poisoning deviation)?

## 4. Định hướng Giải pháp (Proposed Approach)
Đề tài đề xuất kiến trúc **Học liên tục liên kết không đồng nhất (Heterogeneous Federated Continual Learning)** cho IoV IDS, chia làm 2 giai đoạn:
- **Part I (Honest-but-heterogeneous):** Giải quyết sự khác biệt kiến trúc và Non-IID bằng cách chuyển giao tiếp từ "Trọng số mô hình" sang "Nguyên mẫu ngữ nghĩa" (Class-conditioned Semantic Prototypes). Kết hợp Knowledge Distillation (KD) và Local Replay Memory để chống Quên thảm họa.
- **Part II (Byzantine Defense):** Xây dựng cơ chế phòng thủ dựa trên độ tin cậy ngữ nghĩa và thời gian (Temporal-semantic trust) kết hợp với đánh giá độ trôi dạt (Drift conditioning) để phát hiện và cô lập các Node độc hại một cách nhẹ nhàng mà không cần dùng đến các phương pháp mã hóa toán học nặng nề.
