# Geçmiş Temerrüt Kaydı
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Kayıt ne anlama gelir?
Geçmiş kayıt alanı, kişinin daha önceki bir kredisini zamanında ödeyemediği bir dönem olup olmadığını gösterir: Y (var) ya da N (yok). Kavramın tanımı için bkz. "Temerrüt Nedir?".

## Kredi riskini nasıl etkiler?
Geçmişte temerrüt kaydı olanlarda yeni kredide temerrüt oranı %37,9'dur; kaydı olmayanlarda bu oran %18,4'tür. Yani kayıt, riski yaklaşık iki katına çıkarır. KrediLens modelinde de riski en çok artıran etkenlerden biridir.

Bu alan geçmişe ait bir bilgidir ve değiştirilemez. Bu yüzden KrediLens önerilerinde yer almaz.

## Nasıl iyileştirilir?
- Mevcut borçları zamanında ödemek: zamanla yeni ve düzenli ödemeler eski kaydın etkisini azaltır
- Ödeme güçlüğü baş göstermeden bankayla yapılandırma seçeneklerini konuşmak
