# Poetry book recommender: does learning from similar readers beat "just show the bestsellers"?

A data science project at Kaunas University of Technology (MSc Data Science and AI).

## The question

Can a recommender that learns from similar readers suggest poetry books better than simply recommending the most popular books?

Three methods are compared on the same data and the same test:

| Method | Idea in one line |
|---|---|
| Popularity (baseline) | Suggest the most-rated books to everyone |
| User-based collaborative filtering | Find the 50 readers with the most similar taste and suggest what they rated highly |
| Matrix factorisation (truncated SVD) | Describe every reader and book with 20 hidden "taste numbers" and match them |

## Data

The [UCSD Goodreads Book Graph](https://mengtingwan.github.io/data/goodreads.html), poetry subset:

- `goodreads_interactions_poetry.json.gz` (reader, book, rating)
- `goodreads_books_poetry.json.gz` (book details, used only to look up titles)

The raw data is **not included** in this repository. Download the two files from the page above and put them in a folder called `data/`.

If you use this data, please cite the dataset authors:

- Mengting Wan, Julian McAuley. "Item Recommendation on Monotonic Behavior Chains". RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. "Fine-Grained Spoiler Detection from Large-Scale Review Corpora". ACL 2019.

## How the data was prepared

1. Kept only `user_id`, `book_id` and `rating` (2,734,350 rows).
2. Removed rating 0, which means "added to a shelf without rating" (1,505,291 rows, 55%). This left 1,229,059 real ratings.
3. Kept only readers and books with at least 5 ratings, repeating the filter until nothing changed (a "5-core"): 816,977 ratings, 60,104 readers, 17,551 books.
4. Hid a random 20% of each reader's ratings as the test set (`random_state=42`): 655,840 training and 161,137 test ratings.

## How the methods were scored

- **RMSE**: how far the star guesses are from the real hidden ratings, on average (lower is better).
- **HitRate@10**: the share of readers whose top-10 list contains at least one hidden favourite, meaning a hidden book they rated 4 or 5 stars (higher is better).
- **NDCG@10**: like HitRate, but a favourite near the top of the list counts for more (higher is better).

Books a reader already rated in training are removed from their top-10 list.

## Results

| Method | RMSE | HitRate@10 | NDCG@10 |
|---|---|---|---|
| Popularity | 0.926 | 0.303 | 0.152 |
| Collaborative filtering | 0.885 | **0.368** | **0.184** |
| Matrix factorisation | **0.864** | 0.127 | 0.044 |

![Results](figures/results_comparison.png)

**Main findings**

- Collaborative filtering beat popularity on all three scores. Its top-10 lists found a favourite for about 21% more readers.
- Matrix factorisation made the best star guesses (lowest RMSE) but the weakest top-10 lists. The best star guesser was not the best book suggester, so RMSE alone is not enough to judge a recommender.
- Matrix factorisation learned strong taste numbers mostly for a few very famous books (such as Hamlet and The Odyssey) and very little about the rest.
- Ratings are concentrated: the top 1% of books receive 38.6% of all training ratings, which is why the popularity baseline is hard to beat.

More charts are in the [`figures`](figures) folder.

## Limitations

- About 9% of sampled readers gave every book the same stars. Collaborative filtering cannot find similar readers for them.
- Matrix factorisation treats unrated books as "average", which does not tell the model which books people actually choose to read.
- The 5-core threshold, the 50 neighbours and the 20 taste numbers were set once and not tuned.

## Repository layout

```
goodreads-poetry-recommender/
├── data/                  # raw and prepared data (not in the repo, see "Data")
├── figures/               # charts used in the report
├── notebooks/
│   ├── 01_explore.ipynb       # load, explore, remove 0 ratings, 5-core filter
│   ├── 02_clean_split.ipynb   # train/test split
│   └── 03_models.ipynb        # the three methods, scores and charts
├── requirements.txt
└── README.md
```

## How to run it

1. Download the data files into `data/` (see "Data").
2. Create a virtual environment and install the packages:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Open the notebooks in VS Code or Jupyter, choose the `.venv` kernel, and run them in order: `01`, then `02`, then `03`.

`03_models.ipynb` takes several minutes, because collaborative filtering compares every reader with every other reader in batches.

## Author

Eugene Okogun, Kaunas University of Technology