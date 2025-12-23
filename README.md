<h6 align="center">English</h6>

# Overview
This project forecasts CO₂ based on recent CO₂ readings and compares two strategies: **Direct** and **Recursive**. It is also the 3rd project in the basic Machine Learning course taught by YouTuber Việt Nguyễn AI.

## Purpose
### Target:
- **Build a CO₂ Forecasting Model**: Use past CO₂ measurements to predict future CO₂ values.
- **Compare Direct vs Recursive**: Explore and compare the Direct and Recursive forecasting strategies.
- **Learn ML Fundamentals for Forecasting**: Practice handling missing values with interpolation, creating sliding-window features, training models (Linear Regression, optional RandomForest), evaluating with R², MAE, MSE, and visualizing results.

### Benefits to society and related fields:
- **Support Climate Monitoring**: CO₂ forecasting helps track atmospheric trends and supports environmental planning.
- **Early Warning & Planning**: Short-term forecasts can support policy-making and mitigation research.
- **Education & Reproducibility**: Illustrates how to build a transparent baseline for time-series forecasting tasks.
- **Data-Driven Decisions**: Shows that simple models can still be useful when designed appropriately.

### What did I learn from developing this project?
#### Technical skills:
- **Data Cleaning**: Converted timestamps, interpolated missing CO₂ values, and aligned sequences for supervised learning.
- **Sliding-Window Technique**: Created lagged features and multi-step targets for the Direct method.
- **Handling Missing Data**: Applied interpolation before windowing to keep the time series consistent.
- **Time-Based Train/Test Split**: Used an 80/20 chronological split instead of random shuffling.
- **Modeling**: Trained Linear Regression and explored RandomForestRegressor for non-linear patterns.
- **Evaluation**: Used R², MAE, MSE, and visualized predictions against actual values.
- **Multi-step Forecast Design**: Understood and implemented both Direct and Recursive forecasting.
- **Python & sklearn**: Learned how the libraries work and strengthened basic Python skills.

#### Development mindset:
- **Problem Decomposition**: Broke the task into preprocessing, windowing, training, and evaluation.
- **Baseline First**: Started with simple linear models as a baseline reference.
- **Iteration & Comparison**: Used both strategies to understand the trade-off between accuracy and simplicity.
- **Clarity & Reproducibility**: Kept the code small and clear so that results are easy to verify.

## Dataset Overview:
CO₂ time-series data with timestamp (`time`) and concentration (`co2`), including missing values that are interpolated. The univariate series is transformed into a supervised regression problem via sliding windows.

## Key Insights:
- Recent history carries strong signal for short-term CO₂ forecasting.
- **Direct vs Recursive** clearly shows a trade-off between accuracy and simplicity: Direct is usually more accurate, while Recursive is simpler but more error-prone.
- Interpolation stabilizes training without discarding many samples.
- Plots reveal where the model follows the trend well and where errors grow.

## Technical Implementation:
- **Missing-Value Handling**: Interpolated `co2` using `pandas`.
- **Windowing**:
  - Direct: `window_size=5`, predict 3 future steps (`target_0..2`).
  - Recursive: `window_size=5`, predict one step and roll forward.
- **Models**:
  - Direct: multiple `LinearRegression` models.
  - Recursive: a single `LinearRegression` model.
- **Split**: Train 80% / Test 20% in chronological order.
- **Evaluation**: R², MAE, MSE per horizon (Direct) or for the whole forecast (Recursive).
- **Visualization**: Matplotlib plots comparing train, test, and predictions over time.

## Conclusion:
This project demonstrates practical time-series forecasting with missing-data handling and a clear comparison between Direct and Recursive strategies. It highlights how architectural choices affect multi-step accuracy and provides a solid foundation for future improvements with more advanced models.

<br><br>

&nbsp;
<h6 align="center">Tiếng Việt</h6>

# Tổng quan
Đây là project dự đoán CO₂ dựa vào các kết quả CO₂ gần nhất và so sánh hai chiến lược **Direct** và **Recursive**. Ngoài ra, đây cũng là project thứ 3 trong khóa học Machine Learning cơ bản được dạy bởi YouTuber Việt Nguyễn AI.

## Mục đích
### Mục tiêu:
- **Xây dựng Mô hình để dự đoán CO₂**: Dựa vào các dữ liệu CO₂ trước đó và dự báo các dữ liệu CO₂ trong tương lai.
- **So sánh Direct vs Recursive**: So sánh và tiếp cận với mô hình Direct và mô hình Recursive.
- **Học nền tảng ML cho Forecasting**: Thực hành nội suy dữ liệu bị thiếu, tạo đặc trưng cửa sổ trượt, huấn luyện (Linear Regression, tùy chọn RandomForest) và đánh giá bằng R², MAE, MSE, và trực quan hóa dữ liệu.

### Lợi ích cho xã hội và lĩnh vực liên quan:
- **Hỗ trợ Giám sát Khí hậu**: Dự báo CO₂ giúp theo dõi xu hướng khí quyển và lập kế hoạch môi trường.
- **Cảnh báo & Lập kế hoạch**: Dự báo ngắn hạn hỗ trợ chính sách và nghiên cứu giảm thiểu.
- **Giáo dục & Tái lập**: Minh họa cách xây dựng baseline minh bạch cho bài toán chuỗi thời gian.
- **Ra quyết định Dựa trên Dữ liệu**: Cho thấy mô hình đơn giản cũng hữu ích khi được thiết kế phù hợp.

### Tôi đã học được gì từ dự án này?
#### Kỹ năng kỹ thuật:
- **Làm sạch Dữ liệu**: Chuyển đổi thời gian, nội suy giá trị CO₂ bị thiếu, căn chỉnh chuỗi cho học có giám sát (Supervide Learning).
- **Kỹ thuật Cửa sổ Trượt**: Tạo đặc trưng trễ và mục tiêu nhiều bước cho phương pháp Direct.
- **Xử lý Thiếu**: Nội suy trước khi windowing để giữ chuỗi nhất quán.
- **Chia Tập Thời gian**: Chia tập train/test theo trình tự thời gian (80/20) thay vì xáo trộn ngẫu nhiên.
- **Mô hình hóa**: Huấn luyện Linear Regression; thử tùy chọn RandomForestRegressor cho dữ liệu phi tuyến tính.
- **Đánh giá**: Dùng R², MAE, MSE, và trực quan hóa dự báo so với thực tế.
- **Thiết kế Dự báo Nhiều bước**: Hiểu và triển khai Direct và Recursive.
- **Python & sklearn**: Hiểu cách thư viện hoạt động và làm quen với Python cơ bản.

#### Tư duy phát triển:
- **Phân rã Vấn đề**: Chia bài toán thành tiền xử lý, windowing, huấn luyện, đánh giá.
- **Baseline Trước**: Bắt đầu với mô hình tuyến tính đơn giản để có chuẩn tham chiếu.
- **Lặp & So sánh**: Dùng cả hai chiến lược để hiểu đánh đổi giữa độ chính xác và độ đơn giản.
- **Rõ ràng & Tái lập**: Giữ code nhỏ gọn để dễ kiểm chứng.

## Tổng quan Bộ dữ liệu:
Chuỗi thời gian CO₂ với trường thời gian (`time`) và nồng độ (`co2`), có giá trị thiếu được nội suy. Dữ liệu đơn biến được biến đổi thành bài toán hồi quy giám sát qua cửa sổ trượt.

## Những Hiểu biết Chính:
- Lịch sử gần mang tín hiệu mạnh cho dự báo ngắn hạn.
- **Direct vs Recursive** thể hiện đánh đổi chính xác so với đơn giản: Direct thường chính xác hơn, còn Recursive gọn nhẹ hơn nhưng dễ có lỗi.
- Nội suy giúp ổn định huấn luyện mà không phải loại bỏ nhiều mẫu.
- Biểu đồ cho thấy nơi mô hình bám sát xu hướng và nơi lỗi tăng dần.

## Triển khai Kỹ thuật:
- **Xử lý Thiếu**: Nội suy `co2` bằng `pandas`.
- **Cửa sổ**:
  - Direct: `window_size=5`, dự báo 3 bước tới (`target_0..2`).
  - Recursive: `window_size=5`, dự báo một bước rồi lặp.
- **Mô hình**:
  - Direct: nhiều `LinearRegression`.
  - Recursive: một `LinearRegression`.
- **Chia Tập**: Train 80% / Test 20% theo thời gian.
- **Đánh giá**: R², MAE, MSE cho từng chân trời (Direct) hoặc toàn bộ (Recursive).
- **Trực quan**: Biểu đồ Matplotlib so sánh train, test, và dự báo theo thời gian.

## Kết luận:
Dự án này cho thấy cách dự báo chuỗi thời gian thực tế với xử lý dữ liệu bị thiếu và so sánh rõ ràng giữa Direct và Recursive. Nó nhấn mạnh ảnh hưởng của lựa chọn kiến trúc lên độ chính xác nhiều bước, tạo nền tảng vững chắc để nâng cấp lên các mô hình mạnh hơn trong tương lai.
