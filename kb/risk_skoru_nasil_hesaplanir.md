# Risk Skoru Nasıl Hesaplanır?
kaynak: KrediLens model raporu (scripts/train.py, test kümesi 4.858 başvuru)

## Nedir?
KrediLens, temerrüt olasılığını lojistik regresyon ile hesaplar. Her başvuru 14 sayıya çevrilir (gelir, tutar, çalışma süresi, kredi geçmişi, yaş, ev durumu, kredi amacı, temerrüt kaydı). Her sayı bir ağırlıkla çarpılıp toplanır ve sigmoid fonksiyonu bu toplamı 0 ile 1 arasında bir olasılığa çevirir.

## Model nasıl eğitildi?
Ağırlıklar 22.667 başvurudan öğrenildi. Kayıp fonksiyonu (log-loss) konvekstir, yani tek bir en iyi çözüm vardır. Bu çözüm hem gradyan inişi hem de Newton yöntemiyle elle yazılmış kodla bulundu; Newton 7 adımda yakınsadı ve sonuç scikit-learn kütüphanesiyle birebir doğrulandı.

## Ne kadar başarılı?
Model hiç görmediği 4.858 başvuruda 0,81 AUC elde etti: rastgele seçilen bir temerrüde düşen ve bir düşmeyen başvurudan, riskli olanı %81 olasılıkla doğru sıralar. Doğruluk %82,3'tür.

## Neden daha karmaşık bir model değil?
Karar ağacı tabanlı modeller bu veride biraz daha iyi sonuç verdi (AUC 0,87–0,89). Ancak lojistik regresyonun karar sınırı bir düzlemdir. Bu sayede "en az ne değişmeli?" sorusu matematiksel olarak kesin cevaplanabilir (bkz. değişiklik önerisi).
