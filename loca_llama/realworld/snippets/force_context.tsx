import { createContext, useContext, useState, useLayoutEffect, useCallback, useRef, type ReactNode } from 'react';
import type { ForceSide } from '@/data/types';
import { forceThemes } from '@/data/force-themes';

interface ForceContextValue {
  side: ForceSide;
  setSide: (side: ForceSide) => void;
  hasChosen: boolean;
  flashColor: string | null;
}

const ForceContext = createContext<ForceContextValue | null>(null);

const STORAGE_KEY = 'force-side';

export const ForceProvider = ({ children }: { children: ReactNode }) => {
  const [side, setSideState] = useState<ForceSide>(() => {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === 'light' || stored === 'dark' || stored === 'neutral') {
      return stored;
    }
    return 'neutral';
  });

  const [hasChosen, setHasChosen] = useState(() => {
    return localStorage.getItem(STORAGE_KEY) !== null;
  });

  const [flashColor, setFlashColor] = useState<string | null>(null);
  const flashTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const setSide = useCallback((newSide: ForceSide) => {
    setSideState(newSide);
    setHasChosen(true);
    localStorage.setItem(STORAGE_KEY, newSide);

    // Trigger flash with the new side's primary color
    clearTimeout(flashTimerRef.current);
    setFlashColor(forceThemes[newSide].primary);
    flashTimerRef.current = setTimeout(() => setFlashColor(null), 350);
  }, []);

  useLayoutEffect(() => {
    const root = document.documentElement;
    root.setAttribute('data-force-side', side);
  }, [side]);

  return (
    <ForceContext.Provider value={{ side, setSide, hasChosen, flashColor }}>
      {children}
    </ForceContext.Provider>
  );
};

export const useForce = (): ForceContextValue => {
  const context = useContext(ForceContext);
  if (!context) {
    throw new Error('useForce must be used within a ForceProvider');
  }
  return context;
};
