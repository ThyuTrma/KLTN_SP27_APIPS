/* Cyber-Enclave motion controller: video parallax, shrinking navbar, smooth reveals, terminal typewriter & mobile nav */
(() => {
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 1. Mobile navigation toggle
  const toggle = document.querySelector(".menu-toggle");
  const navList = document.getElementById("primary-nav-list");
  if (toggle && navList) {
    const setOpen = (open) => {
      navList.classList.toggle("is-open", open);
      toggle.setAttribute("aria-expanded", String(open));
    };

    toggle.addEventListener("click", () => {
      setOpen(!navList.classList.contains("is-open"));
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && navList.classList.contains("is-open")) {
        setOpen(false);
        toggle.focus();
      }
    });

    navList.addEventListener("click", (event) => {
      if (event.target.closest("a") && navList.classList.contains("is-open")) {
        setOpen(false);
      }
    });
  }

  // 2. Smooth rAF scroll handler: shrinking glass navbar, hero video parallax & reading progress hairline
  const nav = document.getElementById("top-nav");
  const video = document.getElementById("hero-bg-video");
  const scrollMeterFill = document.querySelector(".scroll-meter-fill");
  let scrollTicking = false;

  const runScrollLogic = () => {
    const currentY = window.scrollY;

    if (nav) {
      nav.classList.toggle("is-scrolled", currentY > 40);
    }

    if (video && !prefersReduced) {
      const shift = Math.min(currentY * 0.28, 220);
      video.style.transform = `translate3d(0, ${shift}px, 0) scale(1.04)`;
    }

    if (scrollMeterFill) {
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, Math.max(0, (currentY / docHeight) * 100)) : 0;
      scrollMeterFill.style.setProperty("--scroll-pct", `${pct.toFixed(1)}%`);
    }
  };

  runScrollLogic();
  window.addEventListener(
    "scroll",
    () => {
      if (!scrollTicking) {
        window.requestAnimationFrame(() => {
          runScrollLogic();
          scrollTicking = false;
        });
        scrollTicking = true;
      }
    },
    { passive: true }
  );

  // 3. Accessible video playback control + reduced motion handling
  const videoToggleBtn = document.getElementById("video-toggle-btn");
  if (video) {
    video.muted = true;
    if (prefersReduced) {
      video.pause();
    } else {
      video.play().catch(() => {});
    }
    if (videoToggleBtn) {
      const syncVideoBtn = () => {
        const paused = video.paused;
        videoToggleBtn.textContent = paused ? "Play video" : "Pause video";
        videoToggleBtn.setAttribute("aria-pressed", String(paused));
      };
      video.addEventListener("play", syncVideoBtn);
      video.addEventListener("pause", syncVideoBtn);
      syncVideoBtn();
      videoToggleBtn.addEventListener("click", () => {
        if (video.paused) {
          video.play().catch(() => {});
        } else {
          video.pause();
        }
        syncVideoBtn();
      });
    }
  }

  // 4. IntersectionObserver staggered smooth reveals (.code-reveal)
  const revealNodes = document.querySelectorAll(".code-reveal");
  if (revealNodes.length > 0) {
    if (prefersReduced || !("IntersectionObserver" in window)) {
      revealNodes.forEach((n) => n.classList.add("active"));
    } else {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("active");
              observer.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
      );
      revealNodes.forEach((node) => observer.observe(node));
    }
  }

  // 5. Live interactive terminal typewriter (Home #console)
  const mockInput = document.getElementById("terminal-input-mock");
  if (mockInput) {
    const sequences = [
      "protect --level=mid --exif=strip --ram-only",
      "eval --baselines=fawkes,pgd --swap=inswapper_128",
      "vault --status --disk-writes=0 --ttl=600s",
    ];

    if (prefersReduced) {
      mockInput.textContent = sequences[0];
    } else {
      let seqIdx = 0;
      let charIdx = 0;
      let deleting = false;

      const tickTypewriter = () => {
        const current = sequences[seqIdx];
        if (!deleting) {
          mockInput.textContent = current.substring(0, charIdx + 1);
          charIdx += 1;
          if (charIdx === current.length) {
            deleting = true;
            setTimeout(tickTypewriter, 2000);
            return;
          }
        } else {
          mockInput.textContent = current.substring(0, charIdx - 1);
          charIdx -= 1;
          if (charIdx === 0) {
            deleting = false;
            seqIdx = (seqIdx + 1) % sequences.length;
          }
        }
        setTimeout(tickTypewriter, deleting ? 36 : 82);
      };

      setTimeout(tickTypewriter, 900);
    }
  }
})();
