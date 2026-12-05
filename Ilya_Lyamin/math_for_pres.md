# Слайд 1

## 1. Внешняя награда

Награда среды разреженная: она ненулевая только на последнем шаге эпизода, если агент дошёл до цели:

$$
r^E_t =
\begin{cases}
1 - 0.9\,\dfrac{T}{T_{\max}}, & t = T \text{ и цель достигнута},\\[4pt]
0, & \text{иначе}.
\end{cases}
$$

$T$ — шаг, на котором агент дошёл до цели, $T_{\max}$ — предельная длина эпизода.
Чем быстрее агент дошёл, тем больше награда.

## 2. Функция потерь PPO

На каждом минибатче $\mathcal{B}$ минимизируется

$$
L(\theta) = L_{\text{clip}}(\theta) + L_V(\theta) + L_H(\theta)
$$

$\theta$ — параметры сети агента: она выдаёт политику $\pi_\theta$ и оценку ценности $V_\theta$.

## 3. Функция потерь PPO + RND

$$
L(\theta, \phi) = L_{\text{clip}}(\theta) + L^E_V(\theta) + L^I_V(\theta) + L_H(\theta) + L_{\text{RND}}(\phi)
$$

- две головы ценности: $L^E_V$ для внешней награды и $L^I_V$ для внутренней;
- в $L_{\text{clip}}$ преимущество складывается из двух потоков: $\hat A_t = \,\hat A^E_t + \hat A^I_t$;
- $L_{\text{RND}}$ — ошибка predictor с параметрами $\phi$, она же внутренняя награда.

---

# Слайд 2

## Слагаемые функции потерь

**1. Слагаемое политики**

$$
L_{\text{clip}}(\theta) = -\,\frac{1}{|\mathcal{B}|}\sum_{t \in \mathcal{B}} \min\Big(\rho_t(\theta)\, \hat A_t,\;
\operatorname{clip}\big(\rho_t(\theta), 1-\varepsilon, 1+\varepsilon\big)\, \hat A_t\Big)
$$

- $\rho_t(\theta) = \dfrac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}$ — во сколько раз текущая политика чаще выбирает
  действие $a_t$ в наблюдении $o_t$, чем политика $\theta_{\text{old}}$, которая собирала опыт;
- $\operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)$, $\varepsilon = 0.1$ — не даёт политике за одно обновление уйти далеко от старой;
- $\hat A_t$ — преимущество: насколько действие $a_t$ лучше того, что ожидала value-сеть.
  В PPO $\hat A_t = \hat A^E_t$, в PPO + RND $\hat A_t = \hat A^E_t + \hat A^I_t$.

- $\hat A^E_t$ — внешнее преимущество (PPO и PPO + RND): GAE по награде среды $r^E_t$ с головой $V^E_\theta$,
  Поток эпизодический: на конце эпизода будущее обнуляется:

$$
\delta^E_t = r^E_t + \gamma_E (1 - d_t)\, V^E_\theta(o_{t+1}) - V^E_\theta(o_t), \qquad
\hat A^E_t = \sum_{l \ge 0} (\gamma_E \lambda)^l \Big[\prod_{j=0}^{l-1}(1 - d_{t+j})\Big]\, \delta^E_{t+l},
$$

  где $d_t = 1$, если эпизод закончился на шаге $t$.

- $\hat A^I_t$ — внутреннее преимущество (только PPO + RND): GAE по нормированной внутренней награде $\bar r^I_t$
  с головой $V^I_\theta$, $\gamma_I = 0.99$, $\lambda = 0.95$. Поток неэпизодический: конец эпизода его не обрывает,
  множителя $1 - d_t$ нет:

$$
\delta^I_t = \bar r^I_t + \gamma_I\, V^I_\theta(o_{t+1}) - V^I_\theta(o_t), \qquad
\hat A^I_t = \sum_{l \ge 0} (\gamma_I \lambda)^l\, \delta^I_{t+l}, \qquad
\bar r^I_t = \frac{\epsilon_\phi(o_{t+1})}{\sigma_u},
$$

  где $\epsilon_\phi(o_{t+1})$ — ошибка predictor (пункт 4), $\sigma_u$ — скользящее std дисконтированной суммы внутренних наград.

---

# Слайд 3

## Слагаемые функции потерь (продолжение)

**2. Слагаемое ценности**

$$
L_V(\theta) = \frac{c_V}{2}\, \frac{1}{|\mathcal{B}|}\sum_{t \in \mathcal{B}} \big(V_\theta(o_t) - \hat R_t\big)^2
$$

- $V_\theta(o_t)$ — оценка будущего возврата из наблюдения $o_t$;
- $\hat R_t = \hat A_t + V_{\theta_{\text{old}}}(o_t)$ — цель: оценка настоящего возврата по собранному опыту;
- $c_V = 1$ — коэффициент.

**3. Слагаемое энтропии**

$$
L_H(\theta) = -\,c_H\, \frac{1}{|\mathcal{B}|}\sum_{t \in \mathcal{B}} \mathcal{H}\big(\pi_\theta(\cdot \mid o_t)\big)
$$

- $\mathcal{H}(\pi) = -\sum_a \pi(a)\log \pi(a)$ — энтропия распределения действий;
- $c_H = 0.001$ — коэффициент;
- знак минус: лосс поощряет более случайную политику и не даёт ей рано стать детерминированной.

**4. Слагаемое predictor (только в PPO + RND)**

$$
L_{\text{RND}}(\phi) = \frac{\sum_{t \in \mathcal{B}} m_t\, \epsilon_\phi(o_{t+1})}{\max\big(1, \sum_{t \in \mathcal{B}} m_t\big)}, \qquad
\epsilon_\phi(o) = \frac{1}{k}\,\big\lVert \hat f_\phi(\tilde o) - f(\tilde o) \big\rVert_2^2
$$

- $f$ — target: случайная замороженная сеть, $\hat f_\phi$ — predictor: обучаемая сеть, учится повторять target;
- $k = 512$ — длина выходного вектора обеих сетей;
- $\tilde o = \operatorname{clip}\big((o - \mu)/\sigma,\, -5,\, 5\big)$ — наблюдение, нормализованное по скользящим среднему и std;
- $\epsilon_\phi(o_{t+1})$ — ошибка predictor на следующем наблюдении: мала на знакомых наблюдениях, велика на новых;
  она же внутренняя награда $r^I_t$, которая после деления на std дисконтированной суммы входит в $\hat A^I_t$;
- $m_t \in \{0, 1\}$ — случайная маска: 1 с вероятностью $p = 0.25$, predictor учится на четверти минибатча,
  чтобы не выучить target слишком быстро.
