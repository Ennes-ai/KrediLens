# Kredi Geçmişi Süresi
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Kişinin ilk kredi ürününü kullanmaya başlamasından bu yana geçen yıl sayısıdır. Uzun bir geçmiş, bankaya ödeme alışkanlıkları hakkında daha fazla bilgi verir.

## Kredi riskini nasıl etkiler?
Bu veri setinde kredi geçmişinin süresi tek başına zayıf bir göstergedir. Temerrüt oranı 3 yıl ve altında %23,1, 3–6 yıl arasında %21,7, 6–10 yıl arasında %20,6, 10 yıl üstünde %21,0'dır. Farklar küçüktür. KrediLens modelinde de bu alanın ağırlığı sıfıra yakındır. Bu yüzden "ne yapabilirim?" önerilerinde kredi geçmişi genellikle yer almaz: bekleyerek uzatmak riski fark edilir ölçüde değiştirmez.

Burada süre ölçülüyor, geçmişin kalitesi değil. Geçmişteki ödeme düzeni için bkz. temerrüt kaydı.

## Nasıl iyileştirilir?
- Mevcut kredi ürünlerini düzenli ödeyerek geçmişi sağlıklı tutmak
- Gereksiz yere çok sayıda yeni ürün açmamak
