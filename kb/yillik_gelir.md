# Yıllık Gelir
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Başvuru sahibinin beyan ettiği yıllık gelirdir. Veri setinde ortanca gelir 55.000$'dır.

## Düşük gelir riski nasıl etkiler?
Gelirin düşük olması riski en çok artıran etkenlerdendir. Gelir arttıkça temerrüt oranı belirgin biçimde düşer: 25.000$ ve altında %52,4, 25.000–50.000$ arasında %27,8, 50.000–75.000$ arasında %17,6, 75.000–100.000$ arasında %11,0, 100.000$ üstünde %9,6. KrediLens modelinde gelirin logaritması kullanılır: gelirdeki %10'luk artışın etkisi, gelir düzeyinden bağımsız olarak aşağı yukarı aynıdır.

KrediLens'te gelir değiştirilebilir bir alandır ama en fazla %50 artırılması önerilir. Gelirini artıramayan kullanıcı "gelirimi artıramam" diyerek bu alanı sabitleyebilir; bu durumda öneri diğer alanlardan gelir.

## Nasıl iyileştirilir?
- Düzenli ve belgelenebilir ek gelirleri başvuruya eklemek
- Hane gelirini dikkate alan ortak başvuru seçeneklerini bankaya sormak
