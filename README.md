# Türkçe Kurumsal Doküman Asistanı (RAG)

Şirket politikaları üzerinde Türkçe soru cevaplayan, cevabını kaynak bölümle birlikte veren bir RAG (Retrieval-Augmented Generation) prototipi. Proje dört getirme yöntemini aynı test setinde karşılaştırır, küçük açık modellerle cevap üretir, cevapların kaynağa bağlılığını kontrol eder ve sonuçları basit bir Streamlit arayüzünde gösterir.

**English summary:** A Turkish question-answering prototype over company policy documents. It compares BM25, multilingual-e5 + FAISS, hybrid (RRF) and hybrid + cross-encoder reranking on 36 test questions, generates cited answers with Qwen3-1.7B, checks whether answers stay faithful to the retrieved passages, and serves the pipeline in a Streamlit app. Documents are synthetic (fictional company).

## Ne yapıyor?

```
Soru ──► Rol ve sürüm filtresi ──► Getirme (BM25 / e5+FAISS / hibrit) ──► Yeniden sıralama (20 aday → 5)
                                                                                  │
            Cevap + kaynak numaraları ◄── Qwen3-1.7B (yalnızca bu 5 parçadan) ◄──┘
                     │
                     └──► Kontrol: kaynak gösterildi mi, sayılar kaynakta var mı, "belgelerde yok" doğru mu
```

- **Rol filtresi:** Her belgenin bir erişim etiketi var (`genel`, `ik`, `yonetim`). "Çalışan" rolü İK'ya özel ücret belgesini veya yönetime özel kriz planını hiç görmez.
- **Sürüm filtresi:** Yıllık İzin Politikası'nın eski (v1.0) ve geçerli (v2.0) sürümü birlikte duruyor; yalnızca geçerli sürüm aranır.
- **Kaynak gösterme:** Model her bilgiye `[1]` gibi kaynak numarası ekler; cevap belgelerde yoksa "Bu bilgi belgelerde yer almıyor." yazar.

## Veri

- **Belgeler (`data/belgeler/`):** Kurgusal "Örnek Teknoloji A.Ş." için yazılmış 19 politika belgesi sürümü (izin, uzaktan çalışma, fazla mesai, performans, eğitim, ücret, disiplin, seyahat, satın alma, bilgi güvenliği, parola, BT destek, kişisel veriler, veri saklama, iş sağlığı, kriz planı, etik, oryantasyon). Gerçek bir şirkete ait değildir. Her belgede sürüm, yürürlük tarihi, durum ve erişim etiketi vardır.
- **Veritabanı:** Belgeler ve 126 parça SQLite'ta (`belgeler`, `parcalar` tabloları) tutulur.
- **Soru seti (`data/sorular.jsonl`):** 51 Türkçe soru. 46'sının cevabı belgelerde var, 5'inin yok. Her soru için doğru bölüm (ör. `FIN-01#5`) ve cevapta geçmesi gereken anahtar bilgi (ör. `1.200`) işaretlidir. Sorular iki türdür:
  - `dogrudan`: Belgedeki kelimelerle sorulur ("Babalık izni kaç gün?").
  - `esanlamli`: Farklı kelimelerle sorulur ("Laptopum kaç yılda bir yenileniyor?" ↔ belgede "dizüstü bilgisayar").
- **Bölümler:** Sabit tohumla (42) 11 soru `dev`, 40 soru `test`. Tüm ayarlar ve model seçimi yalnızca `dev` ile yapıldı; `test` sonuçlarına bakılarak hiçbir ayar değiştirilmedi.

## Yöntemler ve neden seçildikleri

| Bileşen | Seçim | Neden |
|---|---|---|
| Parçalama | Her bölüm bir parça; 120 kelimeyi aşarsa cümle sınırından bölünür | Politika bölümleri kısa ve kendi içinde bütün. Dev'de 40 ve 120 kelime arasında fark çıkmadı. |
| Anahtar kelime araması | BM25, kelimelerin ilk 5 harfi | Türkçe eklemeli bir dil; "izin", "iznimi", "izinler" aynı köke inmeli. İlk 5 harf yöntemi Türkçe bilgi erişiminde basit ve etkili bulunmuştur (Can vd., 2008, JASIST 59(3)). Dev'de recall@5: tam kelime 0,70, ilk 5 harf 0,90. |
| Vektör araması | `intfloat/multilingual-e5-base` + FAISS (`IndexFlatIP`) | Türkçeyi destekleyen, CPU'da çalışabilen çok dilli bir model. Eşanlamlı sorular için gerekli. Derlem küçük olduğu için tam (yaklaşık olmayan) arama kullanıldı. |
| Hibrit | Reciprocal Rank Fusion, k = 60 | İki sıralamayı puan ölçeğine bakmadan birleştirir (Cormack vd., 2009). |
| Yeniden sıralama | `BAAI/bge-reranker-v2-m3`, 20 aday → 5 | Soru ve parçayı birlikte okuyan çapraz kodlayıcı; ilk sıradaki parçanın doğru olması cevap modeli için önemli. |
| Cevap modeli | `Qwen/Qwen3-1.7B` (düşünme modu kapalı) | Dev'de iki küçük açık modeli denedim: Qwen2.5-1.5B-Instruct 10 sorunun hiçbirini tam doğru cevaplayamadı ve yalnızca 1'inde kaynak gösterdi; Qwen3-1.7B 7'sini tam doğru cevapladı. |

## Sonuçlar

Değerlendirme: test bölümündeki 36 cevaplanabilir soru, Google Colab (Tesla T4). Köşeli parantezler 10.000 tekrarlı bootstrap ile %95 güven aralığıdır.

### Getirme

| Yöntem | hit@5 | recall@5 | MRR@10 | ms/soru |
|---|---|---|---|---|
| BM25 (ilk 5 harf) | 0,944 | 0,931 [0,85, 1,00] | 0,791 [0,68, 0,89] | 0,3 |
| e5 + FAISS | 1,000 | 1,000 [1,00, 1,00] | 0,964 [0,91, 1,00] | 21,5 |
| Hibrit (RRF) | 0,972 | 0,972 [0,92, 1,00] | 0,917 [0,83, 0,99] | 18,1 |
| Hibrit + yeniden sıralama | 1,000 | 1,000 [1,00, 1,00] | 0,986 [0,96, 1,00] | 341,0 |

- **recall@5:** Doğru bölümlerin kaçta kaçı ilk 5 sonuçta. **MRR@10:** İlk doğru sonucun sırasının tersinin ortalaması (1. sırada 1, 2. sırada 0,5).
- Vektör araması BM25'ten recall@5'te 0,069 yüksek (eşleştirilmiş fark, [0,000, 0,153]). Aralık sıfırı içerdiği için 36 soruyla bu farkın kesin olduğu söylenemez.
- MRR'de fark daha belirgin: BM25 doğru bölümü sık sık 2.–5. sıraya koyuyor; yeniden sıralama onu neredeyse her zaman 1. sıraya taşıyor.
- Hibrit, tek başına vektör aramasından biraz kötü çıktı. Fark tek bir sorudan (S36) geliyor: BM25 bu soruda doğru bölümü hiç bulamadı ve birleşim, vektör aramasının bulduğu bölümü ilk 5'in dışına itti. Yeniden sıralama bu kaybı geri aldı.
- **Sürüm filtresi:** Filtre kapatılınca eski izin politikası BM25'te 10, vektör aramasında 8 soruda ilk 5'e girdi. Filtre açıkken hiç girmedi.

### Cevap üretimi (Qwen3-1.7B, hibrit + yeniden sıralama)

| Ölçüt | Değer |
|---|---|
| Tam doğru cevap (elle etiket) | 24 / 36 (%67) |
| Yanlış veya kaynakla çelişen cevap (elle etiket) | 6 / 36 (%17) |
| Kaynak numarası gösteren cevap | %83 |
| Kaynakta olmayan sayı içeren cevap | %6 |
| Cevabı belgelerde olmayan sorularda doğru "belgelerde yok" | 4 / 4 |
| Ortalama cevap süresi (T4) | 2,9 sn |

Elle etiketlerin dağılımı ve her cevap için not: [`results/manuel_hata_analizi.md`](results/manuel_hata_analizi.md).

**Ana bulgu:** Yanlış cevapların hepsinde doğru bölüm modele verilen 5 parçanın içindeydi. Bu sistemde hata kaynağı getirme değil, 1,7 milyar parametreli cevap modeli.

**Görülen hata türleri:**
- Kaynağı doğru aktarıp ters sonuca varmak ("para yerine izin almak mümkün değildir").
- Kaynakta olmayan bilgi uydurmak ("1,5 veya 2 kat ücret").
- Doğru cevabı yazıp sonuna "belgelerde yer almıyor" eklemek.
- Doğru parça ilk sırada olduğu halde cevap vermemek.

### Otomatik kontrolün doğruluğu

Kurallara dayalı denetleyici, 36 sorunun 34'ünde elle etiketle aynı "doğru / doğru değil" kararını verdi. Elle inceleme sırasında denetleyicide üç hata buldum ve düzelttim: "%70" ile "yüzde 70"nin eşleşmemesi, sorudaki sayının ("200 bin") desteksiz sayılması ve madde numaralarının ("1.") sayı sayılması. Düzeltme yalnızca puanlama kodunu değiştirdi; model çıktıları aynı kaldı ve `scripts/rescore_answers.py` ile yeniden puanlandı. Colab'daki ilk çalıştırmanın ham çıktıları `results/colab_ilk_calisma/` içinde duruyor.

## Sınırlılıklar

- **Kolay ve küçük test seti:** Belgeler ve sorular aynı proje için hazırlandı. Gerçek şirket belgeleri daha uzun, daha dağınık ve birbirine daha çok benzer olur. Vektör araması ve yeniden sıralama recall@5'te tavana (1,00) ulaştı. Bu, yöntemlerin farkını ölçmek için daha zor sorular gerektiğini gösteriyor.
- **36 soru:** Güven aralıkları geniş. Yöntemler arasındaki küçük farklar istatistiksel olarak ayırt edilemiyor.
- **Tek çalıştırma:** Sonuçlar Colab'da bir kez alındı. BM25 sonuçları yerelde (CPU) aynı sayılarla tekrar üretildi; GPU ve CPU arasında modelli sonuçlar küçük farklar gösterebilir.
- **Kural tabanlı kontrol:** Anlam düzeyindeki hataları kaçırabilir (S28 örneği). Bu yüzden test cevapları ayrıca elle etiketlendi.
- **Cevap uzunluğu:** En fazla 160 token; birkaç uzun cevap yarıda kesildi.
- **Süreler:** Ölçülen süreler T4 GPU'ya aittir; dizüstü bilgisayarda CPU ile daha yavaş olur.

## Kurulum ve çalıştırma (Windows)

Python 3.11 veya üstü gerekir. Komutları proje klasöründe PowerShell'de çalıştırın:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

İlk çalıştırmada modeller Hugging Face'ten indirilir (toplam yaklaşık 6 GB).

| İş | Komut |
|---|---|
| Birim testleri | `python -m pytest -q` |
| Veritabanı ve FAISS dizini | `python scripts\build_index.py` |
| Getirme karşılaştırması (test) | `python scripts\evaluate_retrieval.py --split test` |
| Yalnızca BM25 (model indirmeden) | `python scripts\evaluate_retrieval.py --split test --no-dense` |
| Cevap üretimi ve kontrol (test) | `python scripts\evaluate_generation.py --split test` |
| Hepsi tek komutla | `python scripts\run_all.py` |
| Kayıtlı cevapları yeniden puanlama | `python scripts\rescore_answers.py results\colab_ilk_calisma\answers_test_Qwen3-1.7B.jsonl --split test` |
| Web arayüzü | `streamlit run app.py` |

GPU'su olmayan bilgisayarlar için `colab/RAG_Colab.ipynb` defteri bütün deneyleri Google Colab'da ücretsiz T4 GPU ile çalıştırır ve sonuçları `sonuclar.zip` olarak indirir (adımlar: `colab/COLAB_ADIMLARI.md`).

Arayüzde rol, getirme yöntemi ve cevap üretimi kenar çubuğundan seçilir. "Vektör modellerini kullan" kapatılırsa yalnızca BM25 çalışır ve model indirmesi gerekmez.

## Proje yapısı

```
data/belgeler/        19 kurgusal politika belgesi (markdown + üst bilgi)
data/sorular.jsonl    51 soru, doğru bölümler, anahtar bilgiler, dev/test bölümü
src/rag/              text (Türkçe normalleştirme), ingest (SQLite), retriever, generate, faithfulness, metrics
scripts/              build_index, evaluate_retrieval, evaluate_generation, rescore_answers, run_all, colab_full_run
tests/                23 birim testi
app.py                Streamlit arayüzü
colab/                Colab defteri ve adımları
results/              getirme ve üretim sonuçları, elle hata analizi
```

## Geliştirme fikirleri

1. Daha zor bir test seti: birbirine benzeyen bölümler, birden çok belgeyi birleştirmeyi gerektiren sorular, başkalarının yazdığı sorular.
2. Gerçek ve açık lisanslı Türkçe kurumsal metinler (ör. kamu kurumlarının yayımladığı yönetmelikler) ile aynı deneyin tekrarı.
3. Yanlış cevapları azaltmak için daha büyük bir cevap modeli veya istemde "önce kaynaktan cümleyi alıntıla, sonra cevapla" yaklaşımı; etkisi dev setinde ölçülmeli.
4. Kural tabanlı kontrolün yanına cümle düzeyinde doğal dil çıkarımı (NLI) ile bağlılık kontrolü.
5. Büyük derlemde filtreyi aramadan önce uygulayan bir vektör veritabanı (ör. etiket başına ayrı dizin).

## Kaynaklar

- Can, F., Kocberber, S., Balcik, E., Kaynak, C., Ocalan, H. C., & Vursavas, O. M. (2008). Information retrieval on Turkish texts. *Journal of the American Society for Information Science and Technology*, 59(3), 407–421. https://doi.org/10.1002/asi.20750
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*. https://doi.org/10.1145/1571941.1572114
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4). https://doi.org/10.1561/1500000019
- Wang, L. vd. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672.
- Chen, J. vd. (2024). M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. *Findings of ACL 2024*. https://doi.org/10.18653/v1/2024.findings-acl.137 (yeniden sıralama modelinin dayandığı BGE-M3 modeli)

Belgelerdeki şirket, kişi ve kurallar kurgusaldır.
