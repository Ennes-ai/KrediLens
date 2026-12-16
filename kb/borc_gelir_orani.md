# Borç/Gelir Oranı
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Borç/gelir oranı, istenen kredi tutarının yıllık gelire bölünmesiyle bulunur. Örneğin yıllık geliri 40.000$ olan biri 8.000$ kredi isterse oran 0,2'dir: kredi, yıllık gelirin beşte biri kadardır. Veri setindeki başvurularda ortanca oran yaklaşık 0,15'tir.

## Kredi riskini nasıl etkiler?
Bu oran, veri setinde temerrütle en güçlü ilişkili göstergedir. Oran 0,1'in altındayken temerrüt oranı %11,3, 0,1–0,2 arasında %14,8, 0,2–0,3 arasında %22,2'dir. Oran 0,3'ü geçince sıçrama olur: 0,3–0,4 arasında %66,6, 0,4'ün üstünde %74,7. Yani gelirin üçte birinden büyük bir kredi, geri ödemeyi belirgin biçimde zorlaştırır.

KrediLens modeli oranı doğrudan kullanmaz; gelir ve tutarı ayrı ayrı (logaritmalarıyla) kullanır. İkisinin birlikte etkisi bu oranın etkisine çok benzer.

## Nasıl iyileştirilir?
- Daha düşük bir kredi tutarı istemek
- Geliri artırmak ya da belgelenebilir ek gelir göstermek
- Krediyi ihtiyaçla sınırlamak; aynı amaç için birikimin bir kısmını kullanmak
