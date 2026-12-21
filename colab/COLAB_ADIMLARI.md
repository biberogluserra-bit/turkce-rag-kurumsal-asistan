# Colab'da çalıştırma adımları (Windows, ücretsiz)

1. `RAG_Colab.ipynb` dosyasını bilgisayarına indir.
2. Tarayıcıda https://colab.research.google.com adresini aç ve Google hesabınla giriş yap.
3. **Dosya → Not defteri yükle → Gözat** ile `RAG_Colab.ipynb` dosyasını seç.
4. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet**.
5. **Çalışma zamanı → Tümünü çalıştır**. Colab "bu not defteri Google tarafından yazılmadı" diye uyarırsa, defteri biz hazırladığımız için **Yine de çalıştır** diyebilirsin.
6. 20–40 dakika bekle, sekmeyi kapatma. Her adımın sonunda "çıkış kodu 0" yazması iyi demektir.
7. Son hücre `sonuclar.zip` dosyasını indirir. Tarayıcı birden çok indirme için izin isterse izin ver.
8. `sonuclar.zip` dosyasını bana gönder.

Sorun olursa:
- T4 GPU seçilemiyorsa (ücretsiz kota dolmuş olabilir) CPU ile de çalışır, ama 1–2 saat sürer.
- Bir adım hata verirse sonraki adımlar yine çalışır; hata ayrıntısı `sonuclar.zip` içindeki `colab_log.txt` dosyasındadır.
