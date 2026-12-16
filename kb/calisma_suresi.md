# Çalışma Süresi
kaynak: KrediLens veri analizi (Kaggle Credit Risk Dataset, temizlenmiş 32.382 kayıt; tutarlar ABD doları)

## Nedir?
Başvuru sahibinin mevcut işinde kaç yıldır çalıştığıdır. İş istikrarının bir göstergesi olarak kullanılır. Veri setinde bu alanın eksik olduğu başvurularda eğitim verisinin ortancası (4 yıl) kullanılır.

## Kredi riskini nasıl etkiler?
Çalışma süresi uzadıkça temerrüt oranı biraz düşer: 6 aydan kısa %28,0, 6 ay–2 yıl %26,6, 2–5 yıl %20,1, 5–10 yıl %18,1, 10 yıldan uzun %16,2. Ancak çalışma süresi gelirle bağlantılıdır; KrediLens modelinde gelir ve tutar hesaba katıldıktan sonra çalışma süresinin ek etkisi çok küçük kalır. Bu yüzden öneriler genellikle bu alanı içermez.

## Nasıl iyileştirilir?
- İş değişikliği planlanıyorsa büyük bir kredi başvurusunu yeni işte bir süre çalıştıktan sonraya bırakmak
