# Modelin Sınırları
kaynak: KrediLens model raporu (scripts/train.py, test kümesi 4.858 başvuru)

## Neyi bilmez?
- Veri seti ABD kaynaklıdır ve tutarlar dolardır; Türkiye'deki bankaların kullandığı bilgileri ve koşulları yansıtmaz.
- Model kredi notunu, mevcut borçları, faiz oranını, teminatı ve vadeyi kullanmaz.
- Model, geçmişteki başvurulardaki ilişkileri öğrenir. Bu ilişkiler neden-sonuç anlamına gelmez.

## Ne kadar hata yapar?
Test kümesinde doğruluk %82,3, gerçek temerrütleri yakalama oranı %55,9'dur. Yani riskli başvuruların yaklaşık yarısı gözden kaçabilir ve bazı güvenli başvurular riskli görünebilir.

## Bu yüzden
KrediLens'in sonucu bir öz-değerlendirme aracıdır. Kesin bir karar ya da onay olarak yorumlanmamalıdır.
