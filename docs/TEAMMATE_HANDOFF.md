# تحویل بخش A به Arian-Akbari برای شروع تسک‌های B

این فایل نقطهٔ شروع مشترک سامیار و آرین است. تکمیل انتخاب‌ها یا تعریف پروتکل به معنی اجرای آزمایش یا تأیید کیفیت نیست. پیاده‌سازی B1 تا B6 متعلق به آرین است؛ شروع آن طبق برنامه پس از پذیرش تحویل A6 انجام می‌شود.

## ۱. مدل و سخت‌افزار

انتخاب A1 آماده است: مدل `HuggingFaceTB/SmolLM2-135M` با revision ثابت `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`، پردازندهٔ Intel Core i7-13620H، حدود ۱۶ گیگابایت RAM و اجرای CPU روی Windows x64. برای این محیط GPU انویدیا شناسایی نشده است.

نسخه‌های انتخاب‌شده: Python 3.11.9، PyTorch 2.9.1 و Transformers 4.57.3. مرجع پایه FP32، عمق کامل ۳۰ لایه، attention کامل و بدون کاهش توکن است؛ BF16 ذخیره‌شده در checkpoint را با مرجع FP32 یکی نگیرید.

محدودیت‌ها و قابلیت هر روش در [feasibility.md](feasibility.md) و تنظیمات دقیق در [backend-selection.json](../configs/backend-selection.json) ثبت شده‌اند. FP6 شتاب‌گرفته در این سخت‌افزار در دسترس نیست؛ INT4 بومی و early exit آموزش‌دیده تأیید نشده‌اند. emulation باید صریحاً برچسب داشته باشد و جای اجرای بومی معرفی نشود.

## ۲. backend و inference پایه با دستور اجرا

A3 پیاده‌سازی و روی همین CPU اعتبارسنجی شد؛ مرور آرین هنوز لازم است. کد در [backend.py](../src/adaptive_llm_scheduler/backend.py)، راهنمای رابط و تست‌ها در [backend.md](backend.md)، و نسخه‌های دقیق محیط در [backend-cpu-windows.lock.txt](../requirements/backend-cpu-windows.lock.txt) قرار دارند. دستور اجرا از ریشهٔ مخزن در PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/backend-cpu-windows.lock.txt -e .
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
$env:HF_HUB_ETAG_TIMEOUT = '30'
.\.venv\Scripts\python.exe -m adaptive_llm_scheduler --prompt "The capital of France is" --max-new-tokens 8
```

بار اول فایل‌های مدل دانلود می‌شوند؛ برای اجرای بعدی بدون شبکه، `--local-files-only` را اضافه کنید. اگر دانلود قطع شد، همان دستور را دوباره اجرا کنید تا از cache ادامه یابد. این prompt صرفاً یک smoke test ساختگی است و جای آزمایش کیفیت روی دیتاست را نمی‌گیرد.

هر ۱۲ تست، از جمله تکرار خروجی مدل واقعی، پاس شدند. [شواهد اعتبارسنجی](evidence/a3-validation.json) بدون ذخیرهٔ خروجی خام در Git ثبت شده‌اند. رابط مشترک شامل `InferenceRequest` بدون پاسخ مرجع، `GenerationResult`، `capabilities` و `named_stages()` برای دسترسی به لایه‌ها، attention و MLP است. فقط baseline FP32 پشتیبانی می‌شود؛ درخواست روش‌های تقریب هنوز خطای صریح دارد و پیاده‌سازی آن‌ها متعلق به B است. آرین باید تغییرات تقریب را روی همین backend اعمال کند، نه یک pipeline مستقل با تنظیمات متفاوت.

## ۳. دیتاست و معیار کیفیت

پروتکل A2 آماده است: دیتاست انگلیسی `EleutherAI/lambada_openai` با revision ثابت `900124bf3b8235c6daf21033af9948b3f07346c4`؛ ۲۵۶ نمونه برای calibration و ۲۵۶ نمونهٔ مجزا برای evaluation. ساخت manifest پس از فیلتر tokenizer در A4 انجام شد؛ جزئیات آماده‌سازی و محدودیت اجرای فعلی در بخش ۵ آمده است. انتخاب نمونه‌ها با seed برابر ۴۲ و hash محتوایی انجام می‌شود؛ نمونه‌های تکراری نباید بین دو بخش پخش شوند.

معیار کیفیت، تطابق دقیق اولین کلمهٔ تولیدشده با کلمهٔ آخر پنهان‌شده است؛ حروف بزرگ/کوچک و علائم نگارشی اهمیت دارند. شکست‌ها امتیاز صفر دارند و از مخرج حذف نمی‌شوند. تنظیمات همهٔ روش‌ها: greedy، batch برابر ۱، حداکثر ۱۶ توکن جدید، prompt حداکثر ۵۱۲ توکن و بدون truncation. پاسخ مرجع فقط در اختیار evaluator است، نه inference.

جزئیات، scorer آزموده‌شده و تنظیمات در [evaluation-protocol.md](evaluation-protocol.md)، [evaluation-protocol.json](../configs/evaluation-protocol.json) و [evaluation.py](../src/adaptive_llm_scheduler/evaluation.py) قرار دارند. تا زمان freeze تنظیمات، از پاسخ‌های evaluation برای انتخاب روش یا threshold استفاده نکنید.

## ۴. شرط دقیق early exit

تعریف A2 آماده است، اما threshold کالیبره‌شده یا تضمین کیفیت نداریم. برای عمق کاندید `d` از مجموعهٔ ۱۰، ۱۵، ۲۰ و ۲۵، hidden state لایه‌های `d-1` و `d` با final norm و head مشترک به logits تبدیل می‌شود. softmax پایدار FP32 باید در هر دو لایه همان top-1 را بدهد و احتمال هر دو حداقل threshold منتخب از ۰٫۸۰، ۰٫۹۰، ۰٫۹۵ یا ۰٫۹۹ باشد. معیار در prefill و هر گام decode بررسی می‌شود؛ شکست شرط نیازمند بازسازی cache در عمق کامل و ادامهٔ full-depth است.

انتخاب جفت عمق/threshold فقط روی calibration انجام می‌شود: افت accuracy حداکثر ۰٫۰۲ مطلق و توافق کلمهٔ اول با baseline حداقل ۰٫۹۵؛ حداقل یک خروج واقعی هم لازم است. بین جفت‌های مجاز، کمترین عمق و سپس کمترین threshold انتخاب و پیش از evaluation ثابت می‌شود. اگر هیچ جفتی قبول نشد، early exit غیرفعال و عمق ۳۰ استفاده می‌شود. جزئیات fallback، هزینه‌های آن و جلوگیری از نشت پاسخ در بخش early exit پروتکل آمده است؛ پیاده‌سازی و اعتبارسنجی متعلق به B4 است.

## ۵. اندازه‌گیری latency و مصرف منابع

به‌روزرسانی A4: [runner آفلاین](experiments.md) و `configs/experiment.smoke.json` آماده‌اند. ابتدا `python -m adaptive_llm_scheduler.experiments prepare --config configs/experiment.smoke.json` و سپس همان دستور با `run` را در محیط A3 اجرا کنید. manifest واقعی شامل ۲۵۶ calibration، ۲۵۶ evaluation و ۴۶۳۹ reserve است؛ دو نمونهٔ تکراری حذف شدند. اجرای smoke به علت RAM آزاد کمتر از حد ۶ GiB، پیش از بارگذاری مدل با وضعیت `deferred` ثبت شد؛ هنوز نتیجهٔ کیفیت دیتاست نداریم. پس از آزاد شدن حافظه، برای retry مسیر خروجی تازه انتخاب کنید. ابزار latency و منابع همچنان متعلق به A5 است.

قرارداد اولیه در [ARCHITECTURE.md](ARCHITECTURE.md) و پروتکل A2 ثبت شده است؛ ابزار و schema اجرایی در A5 تحویل می‌شوند و هنوز آماده نیستند. برای مقایسهٔ معتبر، بخش A و B باید از همان ابزار، ورودی‌ها، manifest، thread count و مرزهای اندازه‌گیری استفاده کنند.

قرارداد فعلی: ساعت monotonic؛ ۸ warmup از calibration برای هر تنظیم؛ ۳ تکرار زمان‌سنجی روی همان ۲۵۶ ورودی با ترتیب مشترک برای همهٔ روش‌ها. کیفیت روی ۲۵۶ ورودی یکتا محاسبه می‌شود، نه ۷۶۸ نمونهٔ ظاهراً مستقل. بارگذاری مدل و تبدیل یک‌باره جدا گزارش می‌شوند؛ انتخاب توکن، بررسی exit و fallback داخل زمان درخواست‌اند. میانگین به‌تنهایی کافی نیست: نمونه‌های خام، صدک‌ها، توزیع، شکست‌ها و تعداد توکن‌ها باید ثبت شوند.

حافظه با واحد byte و انرژی با joule گزارش می‌شود. روش سنجش RSS/peak و ابزار معتبر انرژی باید در A5 تعیین و آزمایش شوند؛ نبود ابزار انرژی باید «در دسترس نیست» گزارش شود، نه مقدار تخمینی ساختگی یا TDP به جای انرژی واقعی. A3 تنها smoke test عملکردی دارد و جای benchmark A5/B5 را نمی‌گیرد.

## چک‌لیست پذیرش تحویل A6

- [x] انتخاب مدل، revision، سخت‌افزار و ماتریس قابلیت‌ها در A1.
- [x] تعریف دیتاست، معیار کیفیت و قرارداد calibration در A2.
- [x] inference پایه، رابط توسعه و دستور اجرای اعتبارسنجی‌شده در A3؛ مرور آرین باقی است.
- [x] manifest داده‌ها و runner تکرارپذیر در A4؛ retry اجرای واقعی با RAM کافی و مرور آرین باقی است.
- [ ] ابزار مشترک latency/منابع، schema و نمونهٔ نتیجهٔ واقعی در A5.
- [ ] تأیید اجرای baseline و پذیرش تحویل توسط آرین در A6.
