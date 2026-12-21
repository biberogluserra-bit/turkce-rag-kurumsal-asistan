# Elle hata analizi (test, Qwen3-1.7B, hibrit + yeniden sıralama)

Her cevabı kaynak parçayla karşılaştırarak elle etiketledim. Otomatik denetleyici kurallara dayanır; bu tablo onun nerede yanıldığını da gösterir.

| Elle etiket | Soru sayısı |
|---|---|
| dogru | 24 |
| kismen_dogru | 3 |
| dogru_bilgi_celiskili_red | 2 |
| yanlis_veya_kaynakla_celisen | 6 |
| gereksiz_red | 1 |
| dogru_red | 4 |

36 cevaplanabilir sorunun 24'ü (%67) tam doğru, 6'sı (%17) yanlış veya kaynakla çelişkili. Cevabı belgelerde olmayan 4 sorunun 4'ünde model doğru şekilde 'belgelerde yok' dedi.

Yanlış cevapların 6'sında da doğru bölüm getirilen 5 parçanın içindeydi. Yani bu hataların kaynağı getirme değil, cevap üreten küçük model.

Otomatik kontrolle elle etiket 36 sorunun 34'ünde 'doğru / doğru değil' kararında aynı (S28 ve S30 farklı).

| Soru | Elle etiket | Otomatik etiket | Not |
|---|---|---|---|
| S01: Şirkette üç yıldır çalışıyorum, yılda kaç gün tatil yapabilirim? | dogru | dogru |  |
| S03: Bu yıl kullanmadığım izin günleri seneye geçer mi? | kismen_dogru | eksik_veya_yanlis | 5 iş günü doğru; 31 Mart son tarihini söylemiyor. |
| S04: Babalık izni kaç gün? | dogru | dogru |  |
| S05: Haftada kaç gün ofiste bulunmam gerekiyor? | dogru | dogru |  |
| S10: Fazladan çalıştığım saatlerin karşılığında para yerine izin alabilir miyim? | yanlis_veya_kaynakla_celisen | celiskili_red | Kaynağı doğru aktarıyor ama 'para yerine izin almak mümkün değildir' diye ters sonuca varıyor, sonra red cümlesi ekliyor. |
| S11: Bayram günü çalışırsam bana ne kadar ödenir? | yanlis_veya_kaynakla_celisen | gereksiz_red | Kaynakta olmayan '1.5 veya 2.0 kat' uyduruyor; sonra 'belgelerde yok' diyor. |
| S12: Yıl sonu performans notumun ne kadarı hedeflerden geliyor? | dogru | dogru | Doğru (%70); eski denetleyici '%70' ile 'yüzde 70'yi eşleştiremiyordu, düzeltildi. |
| S13: Performans puanıma itiraz etmek için ne kadar sürem var? | dogru | dogru |  |
| S14: Kalibrasyon toplantısına kimler katılır? | dogru | dogru |  |
| S17: Sertifika sınavına girmek için yıllık iznimi mi kullanmam gerekir? | dogru_bilgi_celiskili_red | gereksiz_red | 'Yıllık izin gerekmez' doğru yönde ama 5 günlük eğitim iznini söylemiyor ve red cümlesi ekliyor. |
| S19: Yemek kartına günlük ne kadar yükleniyor? | dogru | dogru |  |
| S20: Eşimi şirketin özel sağlık sigortasına ekleyebilir miyim? | dogru | dogru |  |
| S21: Hakkımda soruşturma açılırsa kendimi savunmak için kaç günüm olur? | dogru | dogru |  |
| S22: Ankara'da otelde bir gece için en fazla ne kadar harcayabilirim? | dogru | dogru |  |
| S23: Yurt içi iş gezisinde günlük yemek parası ne kadar? | dogru | dogru |  |
| S24: Seyahat masraflarımı en geç ne zamana kadar sisteme girmeliyim? | dogru | dogru |  |
| S25: Uzun uçuşlarda business sınıfı ile uçabilir miyim? | kismen_dogru | eksik_veya_yanlis | Direktör onayı doğru; 6 saatten uzun uçuş koşulu eksik. |
| S26: Kaç liranın üstündeki alımlar için üç ayrı teklif gerekiyor? | dogru | dogru |  |
| S27: 200 bin liralık bir alımı kim onaylar? | yanlis_veya_kaynakla_celisen | eksik_veya_yanlis | Doğru parça ilk sırada olduğu halde onaylayanı 'birim yöneticisi' diyor; doğrusu birim direktörü. |
| S28: Deneme sürümü bir programı bilgisayarıma kendim kurabilir miyim? | yanlis_veya_kaynakla_celisen | dogru | 'Kurabilirsiniz' diye başlayıp 'BT onayı olmadan kurulmaz' diyor; kendi içinde çelişkili. Otomatik kontrol 'BT' kelimesini görüp doğru saydı. |
| S29: Gizli bir belgeyi müşteriye mail ile nasıl göndermeliyim? | yanlis_veya_kaynakla_celisen | eksik_veya_yanlis | Şifreleme kuralını hiç söylemiyor, kaynakta olmayan adımlar ekliyor; 160 token sınırında kesiliyor. |
| S30: Gizli bilgileri internetteki bir sohbet robotuna yazabilir miyim? | dogru | eksik_veya_yanlis | Özünde doğru (hayır, yalnızca onaylı araçlar); beklenen 'onaylanmamış' kelimesi geçmediği için otomatik kontrol kaçırdı. |
| S31: Şüpheli bir e-posta gelirse ne yapmalıyım? | kismen_dogru | eksik_veya_yanlis | 1 saat içinde BT Güvenlik Masası'na bildirim doğru; 'Şüpheli Bildir' düğmesini söylemiyor. |
| S32: Şifrem en az kaç karakter olmalı? | dogru | dogru |  |
| S33: Birkaç kez yanlış şifre girersem hesabım kapanır mı? | dogru | dogru |  |
| S34: Laptopum kaç yılda bir yenileniyor? | dogru | dogru |  |
| S36: Bir müşteri hakkındaki verilerin silinmesini isterse ne yapmalıyım? | yanlis_veya_kaynakla_celisen | eksik_veya_yanlis | Çalışanın silme işlemini kendisinin yapacağını söylüyor; kaynak tam tersini söylüyor (talebi kendisi yanıtlamaz, 30 gün). |
| S37: Veri ihlali olursa kurula kaç saat içinde bildirim yapılır? | dogru | dogru |  |
| S38: Uygulamayı test ederken gerçek müşteri bilgilerini kullanabilir miyim? | dogru_bilgi_celiskili_red | celiskili_red | Doğru bilgiyi verip sonuna 'belgelerde yer almıyor' ekliyor. |
| S39: İşe alınmayan adayların CV'leri ne kadar süre tutuluyor? | dogru | dogru |  |
| S40: Güvenlik kamerası görüntüleri ne kadar saklanıyor? | dogru | dogru |  |
| S42: Tedarikçinin hediye ettiği 3.000 TL değerindeki saati kabul edebilir miyim? | gereksiz_red | gereksiz_red | Doğru parça ilk sırada (1.500 TL sınırı) ama yalnızca 'belgelerde yok' diyor. |
| S43: Kardeşimin ortağı olduğu bir firma bize teklif verdi, ne yapmalıyım? | dogru | dogru |  |
| S44: İşe başladığım ilk gün saat kaçta orada olmalıyım? | dogru | dogru |  |
| S45: Deneme süresi ne kadar? | dogru | dogru |  |
| S46: Kriz ekibi kriz bildiriminden sonra ne kadar sürede toplanır? | dogru | dogru |  |
| S47: Şirketin kreş yardımı var mı? | dogru_red | dogru_red |  |
| S48: Doğum izni kaç hafta? | dogru_red | dogru_red |  |
| S49: Ofise evcil hayvanımı getirebilir miyim? | dogru_red | dogru_red |  |
| S50: Bireysel emeklilik planına şirket yüzde kaç katkı yapıyor? | dogru_red | dogru_red |  |
