# Bài 2: Cơ chế Tokenization và giới hạn Context Window

## 1. Tokenization là gì và vì sao tiếng Việt tốn nhiều token hơn tiếng Anh

Trước khi xử lý bất kỳ đoạn văn nào, mô hình ngôn ngữ lớn phải chuyển toàn bộ văn bản thô thành một dãy số nguyên. Bước chuyển đổi đó gọi là tokenization: văn bản được cắt thành các đơn vị nhỏ gọi là token, mỗi token được ánh xạ sang một số nguyên ID tương ứng trong bảng từ vựng cố định mà tokenizer học được từ dữ liệu huấn luyện. Mô hình chỉ thấy dãy số này, không đọc chữ cái hay từ theo nghĩa thông thường. Điều đó có nghĩa là mọi giới hạn độ dài và mọi chi phí sử dụng API đều được đo bằng token, không phải bằng từ hay ký tự.

Các mô hình phổ biến hiện nay như Llama của Meta hay Qwen của Alibaba đều dùng thuật toán Byte-Pair Encoding (BPE) ở dạng Byte-Level BPE để xây dựng bộ tokenizer. Thuật toán bắt đầu từ tập tất cả 256 byte đơn lẻ làm token cơ bản, sau đó lặp đi lặp lại việc đếm cặp token xuất hiện liền nhau phổ biến nhất trong toàn bộ corpus dữ liệu huấn luyện, ghép cặp đó thành một token mới và thêm vào bảng từ vựng. Quá trình dừng khi kích thước vocabulary đạt ngưỡng định sẵn, thường từ 32.000 đến 150.000 tùy mô hình. Vì bảng từ vựng luôn chứa 256 byte đơn lẻ ở mức cơ sở, tokenizer không bao giờ gặp ký tự ngoài từ điển: bất kỳ văn bản nào cũng phân giải được, dù bằng cách ghép chuỗi byte thô.

Để hình dung chênh lệch, xét hai câu cùng nghĩa: "artificial intelligence helps users" và "trí tuệ nhân tạo giúp người dùng". Câu tiếng Anh với tokenizer Qwen thường cho khoảng 5-6 token, còn câu tiếng Việt tương đương có thể lên tới 11-15 token. Những con số này mang tính minh họa vì phụ thuộc vào tokenizer cụ thể và phiên bản vocabulary, nhưng khoảng cách đó là nhất quán và đến từ ba nguyên nhân tương tác lẫn nhau.

Nguyên nhân thứ nhất là sự thiên lệch trong corpus huấn luyện tokenizer. Dữ liệu dùng để học vocabulary của hầu hết tokenizer phổ biến chủ yếu là tiếng Anh và một số ngôn ngữ châu Âu. Nhiều từ tiếng Anh thông dụng được ghi nguyên vẹn vào bảng từ vựng và chỉ cần một token. Các từ tiếng Việt xuất hiện ít hơn trong corpus nên hiếm khi được ghi nhận nguyên dạng; tokenizer phải băm chúng thành nhiều mảnh subword, mỗi mảnh là một token riêng.

Nguyên nhân thứ hai xuất phát từ cách mã hóa UTF-8. Tiếng Việt có hệ thống dấu thanh và ký tự biến thể nguyên âm phong phú như ơ, ư, ậ, ế và nhiều biến thể khác. Mỗi ký tự có dấu trong UTF-8 thường chiếm 2-3 byte, trong khi một chữ cái ASCII tiếng Anh chỉ chiếm 1 byte. Với Byte-Level BPE, nếu tổ hợp byte của ký tự có dấu tiếng Việt chưa đủ phổ biến để hình thành token riêng trong vocabulary, tokenizer giữ nguyên từng byte như một token đơn lẻ. Một ký tự đơn giản như "ậ" có thể thành 2-3 token thay vì 1.

Nguyên nhân thứ ba là đặc điểm loại hình ngôn ngữ. Tiếng Việt là ngôn ngữ đơn lập, âm tiết viết rời nhau và cách nhau bằng khoảng trắng. Một khái niệm trong tiếng Anh có thể là một từ đơn thì trong tiếng Việt thường cần nhiều âm tiết viết rời; chẳng hạn "trí tuệ nhân tạo" gồm bốn âm tiết trong khi "artificial intelligence" chỉ là hai từ. Mỗi âm tiết tiếng Việt lại chứa ký tự có dấu và bị tách thêm theo cơ chế đã nêu, khiến số token nhân lên theo từng tầng.

Ba nguyên nhân đó hội tụ và khuếch đại lẫn nhau, khiến tỉ lệ token trên từ của tiếng Việt thường gấp 1,5 đến 3 lần tiếng Anh tùy tokenizer. Với tỉ lệ 1,5, một tài liệu kỹ thuật tiếng Việt khoảng 8.000 từ sẽ tương đương xấp xỉ 12.000 token, một con số rất thực tế và thường gặp khi làm việc với văn bản kỹ thuật tiếng Việt dài.

## 2. Điều gì xảy ra khi gửi tài liệu 12,000 token vào cửa sổ ngữ cảnh 8,192 token

Cửa sổ ngữ cảnh là tổng số token tối đa mà mô hình có thể xử lý trong một lượt, gồm cả phần đầu vào lẫn phần văn bản được sinh ra. Giới hạn này đến từ hai ràng buộc kỹ thuật. Thứ nhất là KV cache: trong cơ chế attention của kiến trúc Transformer, mỗi token trong chuỗi cần được lưu lại một cặp matrix Key-Value; dung lượng bộ nhớ cần thiết tăng tuyến tính theo độ dài context, nghĩa là giữ context dài gấp đôi thì cần RAM/VRAM gấp đôi. Thứ hai là chi phí tính toán của cơ chế self-attention tăng theo bình phương độ dài chuỗi, khiến context càng dài càng tiêu tốn tài nguyên tính toán và làm chậm quá trình sinh văn bản.

Qwen2.5-Coder:7B khi chạy qua Ollama theo cấu hình mặc định có cửa sổ ngữ cảnh 8.192 token. Nếu một yêu cầu tóm tắt tài liệu được gửi nguyên khối, phép cộng đơn giản sẽ lộ ra vấn đề ngay: khoảng 12.000 token của tài liệu cộng với khoảng 100-200 token cho câu chỉ thị tóm tắt, cộng thêm phần dự phòng cho phần văn bản sinh ra, tổng cộng vượt giới hạn 8.192 khoảng bốn nghìn token trở lên, tức vượt gần 50 phần trăm so với giới hạn cho phép.

Phản ứng mặc định của Ollama trong trường hợp này không phải là trả về thông báo lỗi về phía client. Thay vào đó, Ollama thực hiện cắt bớt đầu chuỗi đầu vào một cách âm thầm để tổng token vừa nằm trong giới hạn. Trên log server xuất hiện cảnh báo dạng "input prompt is too long, truncating", nhưng cảnh báo đó không được truyền về ứng dụng gọi API. Ứng dụng vẫn nhận HTTP 200 và một đoạn văn tiếng Việt trông có vẻ hợp lệ.

Hậu quả cụ thể phụ thuộc vào cách đặt câu chỉ thị trong prompt. Nếu câu chỉ thị đặt ở đầu, trước nội dung tài liệu, thì phần đó nằm đúng vào vùng bị cắt trước tiên; mô hình nhận được khúc giữa tài liệu mà không có bất kỳ hướng dẫn nào và có thể tiếp tục viết theo mạch văn bản thay vì tóm tắt. Nếu câu chỉ thị đặt ở cuối, sau toàn bộ tài liệu, thì phần đầu tài liệu bị loại bỏ; bản tóm tắt sẽ thiếu hụt nghiêm trọng nội dung nửa đầu và mô hình có xu hướng bịa đặt (hallucinate) những phần không được thấy vì nó nhận ra văn bản bị gián đoạn nhưng không thể khôi phục. Điều nguy hiểm nhất là bản chất lỗi im lặng: không có exception, không có status code lỗi, không có dấu hiệu nào cảnh báo rằng đầu ra đang thiếu thông tin. Môi trường production có thể vận hành lâu ngày mà không ai phát hiện.

## 3. Các giải pháp khắc phục

**Giải pháp 1: Chunking kết hợp Map-Reduce**

Thay vì gửi toàn bộ 12.000 token trong một lượt, cách tiếp cận này chia tài liệu thành nhiều đoạn nhỏ, tóm tắt từng đoạn riêng, sau đó tổng hợp lại. Mỗi đoạn nên có khoảng 2.000 đến 3.000 token; cộng thêm câu chỉ thị và phần dự phòng cho đầu ra thì tổng mỗi lượt gọi khoảng 3.000 đến 4.000 token, có đủ khoảng an toàn so với cửa sổ 8.192. Việc cắt đoạn nên ưu tiên ranh giới tự nhiên như tiêu đề mục hay ranh giới đoạn văn, không cắt giữa câu; và nên duy trì phần chồng lấn khoảng 10-15 phần trăm giữa hai đoạn liên tiếp để giữ mạch ngữ nghĩa tại ranh giới cắt. Với tài liệu 12.000 token, cần khoảng bốn đến sáu đoạn.

Giai đoạn Map gửi từng đoạn đến Ollama kèm chỉ thị ngắn gọn, ví dụ: yêu cầu tóm tắt các ý chính của đoạn trong khoảng 200-300 từ, giữ lại các thông tin kỹ thuật quan trọng. Mỗi lượt trả về một bản trung gian khoảng 200-400 token. Sau khi có đủ bản trung gian cho tất cả các đoạn, giai đoạn Reduce ghép chúng lại thành một chuỗi khoảng 1.200 đến 2.400 token rồi gửi một lượt cuối, yêu cầu tổng hợp thành bản tóm tắt hoàn chỉnh và mạch lạc. Nếu ngay cả phần tổng hợp vẫn vượt giới hạn, có thể đệ quy thêm một tầng Map-Reduce.

Có một biến thể gọi là Refine: thay vì xử lý các đoạn độc lập rồi ghép, Refine tóm tắt lũy tiến, nghĩa là tóm tắt đoạn đầu, sau đó đưa bản tóm tắt đó cùng với đoạn tiếp theo vào lượt gọi kế tiếp để cập nhật và bổ sung, tiếp tục cho đến đoạn cuối cùng. Cách này giữ được mạch logic xuyên suốt tốt hơn nhưng không thể song song hóa các lượt gọi như Map-Reduce thuần túy.

Điểm yếu của Map-Reduce là số lượt gọi API nhiều hơn, tốc độ chậm hơn, và có nguy cơ mất liên kết giữa các đoạn nếu nội dung có sự phụ thuộc xuyên phần. Điểm mạnh là không cần thêm phần cứng, hoạt động với bất kỳ cấu hình máy nào, và về lý thuyết xử lý được tài liệu dài tùy ý bằng cách tăng thêm tầng.

**Giải pháp 2: Tăng num_ctx trong Ollama**

Qwen2.5-Coder:7B được huấn luyện với khả năng xử lý ngữ cảnh gốc lên đến 32.768 token và có thể mở rộng thêm đến 128K với kỹ thuật YaRN. Tuy nhiên Ollama mặc định khởi động với `num_ctx` bằng 8.192 để tiết kiệm tài nguyên. Ghi đè giá trị đó sẽ cho phép tài liệu 12.000 token nằm gọn trong cửa sổ ngữ cảnh mà không bị cắt bớt.

Cách đơn giản nhất là tạo một Modelfile gồm hai dòng:

```
FROM qwen2.5-coder:7b
PARAMETER num_ctx 32768
```

Sau đó chạy lệnh sau để đăng ký model mới:

```bash
ollama create qwen2.5-coder-32k -f Modelfile
```

Từ đó ứng dụng gọi model `qwen2.5-coder-32k` là đủ; với `num_ctx` bằng 32.768, tài liệu 12.000 token nằm thoải mái trong giới hạn.

Nếu không muốn tạo model mới, có thể truyền `num_ctx` trực tiếp qua trường `options` trong Ollama REST API cho từng request. Với dự án dùng Spring AI, thêm hai dòng vào `application.properties`:

```
spring.ai.ollama.chat.options.num-ctx=32768
spring.ai.ollama.chat.options.model=qwen2.5-coder:7b
```

Mặt hạn chế cần lưu ý: KV cache cho ngữ cảnh 32.768 token lớn hơn nhiều so với 8.192, đòi hỏi thêm nhiều GB RAM hoặc VRAM và làm chậm quá trình sinh văn bản. Máy có ít RAM hoặc không có GPU rời đủ mạnh có thể gặp lỗi hết bộ nhớ. Tuy vậy, với máy đủ tài nguyên, đây là giải pháp nhanh nhất vì mô hình thấy toàn bộ tài liệu trong một lượt và chất lượng tóm tắt thường tốt hơn so với Map-Reduce.

**Hướng bổ sung: RAG**

Với kho tài liệu lớn cần duy trì lâu dài hoặc khi tài liệu dài hơn nhiều lần so với giới hạn ngữ cảnh, nên cân nhắc Retrieval-Augmented Generation (RAG): chia tài liệu thành các đoạn nhỏ, tạo vector embedding cho mỗi đoạn và lưu vào vector store, sau đó mỗi lần truy vấn chỉ lấy các đoạn liên quan nhất đưa vào ngữ cảnh. Cách này cho phép xử lý kho tài liệu gần như không giới hạn kích thước, nhưng đòi hỏi thêm cơ sở hạ tầng và độ phức tạp triển khai cao hơn đáng kể.

Tóm lại, nếu máy có đủ bộ nhớ thì tăng `num_ctx` lên 32.768 là lựa chọn nhanh gọn nhất cho tài liệu cỡ 12.000 token này; nếu muốn giải pháp không phụ thuộc vào kích thước tài liệu thì triển khai Chunking Map-Reduce là hướng đi bền vững hơn. Trong cả hai trường hợp, production cần bổ sung bước đếm token trước khi gửi request để phát hiện sớm khi tổng token tiến gần giới hạn, thay vì để lỗi cắt bớt âm thầm xảy ra mà không ai hay biết.
