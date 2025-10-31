This project was initially made on Intel i5 3300 cpu + gtx 1050 + 16gb ram <- absolutely horrendous
Upgrade to Ryzen 5 7500f + gtx 1050 + 16gb ram brought little improvement

###AuroraFinder
Это курсовой проект за 3 курс.

Цель проекта - подтверждение на практике идеи о возможности автоматизации наблюдений за природными явлениями в небе.
В качестве примера как наблюдаемое явление выбрано северное сияние - слабо исследованная в вопросах автоматического визуального обнаружения тема.

Для выполнения задачи выбран ансамбль из двух моделей - сегментатора и классификатора.

Обучение сегментатора производится на основе UNet модели от PyTorch, являющейся довольно популярной для выполнения задач такого типа.


Для задачи сегментации, обучающим набором как правило является SkyFinder от https://zenodo.org/records/5884485:

Mihail RP, Workman S, Bessinger Z, Jacobs N. 2016. Sky Segmentation in the Wild: An Empirical Study. In: IEEE Winter Conference on Applications of Computer Vision (WACV). 1–6. DOI: 10.1109/WACV.2016.7477637.

@inproceedings{mihail2016sky,
  author = {Mihail, Radu Paul and Workman, Scott and Bessinger, Zach and Jacobs, Nathan},
  booktitle = {IEEE Winter Conference on Applications of Computer Vision (WACV)},
  pages = {1--6},
  doi = {10.1109/WACV.2016.7477637},
  title = {Sky Segmentation in the Wild: An Empirical Study},
 year = {2016}
}


Для задачи классификации, обучающим набором выбрано сочетание записей неба с дней с низкой активностью и:
 Zhong, Y., Huang, R., Zhao, J., Zhao, B., & Liu, T. (2018). Aurora Image Classification Based on Multi-Feature Latent Dirichlet Allocation. Remote Sensing, 10(2), 233. https://doi.org/10.3390/rs10020233

На основе опыта сбора части обучающего набора данных с записей, рекомендую использовать собсственные записи нужного формата, размеченные покадрово, ессли таковые имеются.


В ходе исследования, для обучения более объёмных моделей была использована среда T4 GPU от Google Colab. Код, содержащийся в блокнотах, рассчитан на исполнение в этой среде с подключённым облачным хранилищем GoogleDrive.

Все остальноые скрипты исполняются в обычной среде python 3.9 - 3.12.